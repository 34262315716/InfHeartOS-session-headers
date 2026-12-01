"""One searchable file-aware conversation library; bodies load only on open."""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import TYPE_CHECKING
from collections.abc import Callable

import bpy
from slimgui import imgui

from .. import project_handoff
from ... import task_status
from ...gui.task_status_text import task_state_text
from ...context_menu.core import ContextMenuRenderer, MenuItem
from ...gui.app.themes import get_theme
from ...gui.app.themes.scheme import state
from ...gui.controls import (
    Box, Button, Dropdown, DropdownItemContext, IconButton, Toggle, dropdown_style,
    icon_button_style, text_button_style,
)
from ...gui.input_fields import input_field
from ...gui.overlay_manager import OverlayLevel
from ...gui.panel_header import PanelHeaderState, draw_panel_header
from ...gui.paint import BoxStyle, draw_ellipsized_text
from ...gui.texture import TexturePool
from ...gui.tooltip import draw_text_tooltip
from ...gui.window_bounds import center_pos_in_safe, get_viewport_safe_rect
from ..sessions.history_query import history_type, source_label
from ..sessions.index import history_record
from ....i18n import _T

if TYPE_CHECKING:
    from .agent_panel import AgentPanel
    from ..sessions import Session
    from ..sessions.history_query import HistoryProject

_POPUP = "##GenesisConversationHistory"
_ACTIONS_POPUP = "##GenesisConversationActions"
_OWNER = "genesis:conversation-library"
_SCOPES = (
    ("all", "All files"), ("current", "Current file"),
    ("file", "Choose a file"), ("unassigned", "Unassigned file"),
)
_TYPES = (
    ("all", "All conversation types"), ("creative", "Creative chats"),
    ("training", "Training chats"), ("scoped", "Scoped chats"),
)
_TYPE_LABELS = {"creative": "Creative", "training": "Training", "scoped": "Scoped"}


class SessionHistoryView:
    def __init__(self) -> None:
        self._app = None
        self._open_requested = False
        self._header_state = PanelHeaderState()
        self._close_requested = False
        self.scope = "all"
        self.project_id = ""
        self.include_archived = False
        self.conversation_type = "all"
        self.search = ""
        self.selected: set[str] = set()
        self.window_rect: tuple[float, float, float, float] | None = None
        self.control_rects: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
        self._settings_loaded = False
        self._selection_mode = False
        self._rows: list[Session] = []
        self._projects: tuple[HistoryProject, ...] = ()
        self._row_labels: dict[str, tuple[str, str, str]] = {}
        self._row_details: dict[str, tuple[str, str, str]] = {}
        self._source_available: set[str] = set()
        self._source_checks: dict[tuple[str, str, str, str], tuple[float, bool]] = {}
        self._cache_key: tuple | None = None
        self._refresh_at = 0.0
        self._rename_id = ""
        self._rename_text = ""
        self._rename_focus = False
        self._confirm_delete: tuple[str, ...] = ()
        self._delete_preview: tuple[tuple[str, str], ...] = ()
        self._error = ""
        self._theme = None
        self._reset_scroll = False
        self._scope_dropdown = Dropdown(dropdown_style(), "##HistoryScope")
        self._project_dropdown = Dropdown(dropdown_style(), "##HistoryProject")
        self._type_dropdown = Dropdown(dropdown_style(), "##HistoryType")
        self._scope_dropdown.item_overlay(self._scope_option)
        self._project_dropdown.item_overlay(self._project_option)
        self._type_dropdown.item_overlay(self._type_option)
        self._menu_session: Session | None = None
        self._menu_requested = False
        self._menu_anchor = ((0.0, 0.0), (0.0, 0.0))
        self._menu_items: list[MenuItem] = []
        self._menu_key: tuple | None = None

    def _type_option(self, item: DropdownItemContext) -> None:
        x, y = item.position
        self.control_rects["type:" + str(item.value)] = (x, y), (x + item.size[0], y + item.size[1])

    def _scope_option(self, item: DropdownItemContext) -> None:
        x, y = item.position
        self.control_rects["scope:" + str(item.value)] = (x, y), (x + item.size[0], y + item.size[1])

    def _project_option(self, item: DropdownItemContext) -> None:
        x, y = item.position
        self.control_rects["project:" + str(item.value)] = (x, y), (x + item.size[0], y + item.size[1])
        if item.hovered:
            project = next((entry for entry in self._projects if entry.id == str(item.value)), None)
            if project is not None and project.path:
                self._tooltip(project.path)

    def toggle(self) -> None:
        if imgui.is_popup_open(_POPUP):
            self._close_requested = True
        else:
            self._open_requested = True

    def _styles(self) -> None:
        theme = get_theme()
        if self._theme is theme:
            return
        self._theme = theme
        secondary = theme.controls.buttons.secondary
        self._button_style = text_button_style(secondary.fill, secondary.label, rounding=theme.radius.control)
        self._icon_style = icon_button_style(secondary.fill, secondary.label, rounding=theme.radius.control)
        self._selected_style = text_button_style(state(theme.palette.accent), state((1, 1, 1, 1)),
                                                 rounding=theme.radius.control)
        self._box_style = BoxStyle(rounding=theme.radius.card, fill=theme.palette.bg_base)
        self._scope_dropdown.style(dropdown_style())
        self._project_dropdown.style(dropdown_style())
        self._type_dropdown.style(dropdown_style())

    def _tooltip(self, text: str, *, title: str = "") -> None:
        if self._app is None:
            return
        lines = text.splitlines()
        # Shared tooltip headings are intentionally a single ellipsized line.
        # Conversation titles belong in the wrapped body so their full text is readable.
        draw_text_tooltip(self._app, title or lines[0], lines if title else lines[1:],
            anchor=(tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())))

    def _remember_rect(self, key: str) -> None:
        self.control_rects[key] = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())

    def _button(self, key: str, label: str, width: float, height: float, *, selected: bool = False) -> bool:
        skin = self._selected_style if selected else self._button_style
        clicked = Button(skin, "##History" + key).size(width, height).render(label)
        self._remember_rect(key)
        return clicked

    def _icon(self, key: str, icon: str, tooltip: str, size: float, *, detail: str = "") -> bool:
        clicked = IconButton(self._icon_style, "##History" + key).size(size, size).icon_size(size * .50).render(icon)
        self._remember_rect(key)
        if imgui.is_item_hovered():
            self._tooltip(_T(tooltip) + ("\n" + detail if detail else ""))
        return clicked

    def _load_settings(self, panel: AgentPanel) -> None:
        if self._settings_loaded:
            return
        settings = panel.service.config.conversation_history_settings()
        self.scope = str(settings["scope"])
        self.project_id = str(settings["project_id"])
        self.include_archived = bool(settings["include_archived"])
        self.conversation_type = str(settings.get("conversation_type", "all"))
        self._settings_loaded = True

    def _persist_settings(self, panel: AgentPanel) -> None:
        # Browsing preferences are global; changing the open .blend before the
        # queued write runs must not discard the user's explicit filter choice.
        scope, project_id, archived = self.scope, self.project_id, self.include_archived
        conversation_type = self.conversation_type

        def save(_context) -> None:
            try:
                panel.service.config.set_conversation_history_settings(
                    scope=scope, project_id=project_id, include_archived=archived,
                    conversation_type=conversation_type)
            except (OSError, ValueError) as exc:
                self._error = str(exc)

        panel.app.schedule_action(save)

    def _filters_changed(self, panel: AgentPanel) -> None:
        self.selected.clear()
        self._confirm_delete = ()
        self._delete_preview = ()
        self._reset_scroll = True
        self._invalidate()
        self._persist_settings(panel)

    def _refresh(self, panel: AgentPanel) -> None:
        revision, identities = panel.service.session_ids_snapshot()
        project = panel.service.project_snapshot()
        key = revision, project, self.scope, self.search, self.project_id, self.include_archived, self.conversation_type
        now = time.monotonic()
        if key == self._cache_key and now < self._refresh_at:
            return
        if self._cache_key is not None and key[2:] != self._cache_key[2:]:
            self._reset_scroll = True
        self._rows = panel.service.history_sessions(
            scope=self.scope, search=self.search, project_id=self.project_id,
            include_archived=self.include_archived, conversation_type=self.conversation_type)
        self._projects = panel.service.history_projects()
        # No invisible selections survive a changed search or archive action.
        self.selected.intersection_update(identities.intersection(session.id for session in self._rows))
        self._row_labels = {
            session.id: (
                source_label(session, project[1], project[2]),
                time.strftime("%Y-%m-%d %H:%M", time.localtime(session.updated_at)),
                project[2] if session.project_id and session.project_id == project[1] else session.project_path,
            ) for session in self._rows
        }
        self._row_details = {}
        self._source_available.clear()
        source_checks: dict[tuple[str, str, str, str], tuple[float, bool]] = {}
        for session in self._rows:
            record = history_record(session)
            self._row_details[session.id] = (
                str(record.get("full_title") or session.title or session.display_title),
                str(record.get("summary") or ""), history_type(record),
            )
            if not session.project_id or session.project_id == project[1] or not session.project_path:
                continue
            source_key = session.project_id, session.project_path, project[1], project[2]
            checked = source_checks.get(source_key) or self._source_checks.get(source_key)
            if checked is None or now >= checked[0]:
                checked = now + 10.0, not bool(self._source_error(session, project[1], project[2]))
            source_checks[source_key] = checked
            if checked[1]:
                self._source_available.add(session.id)
        self._source_checks = source_checks
        self._cache_key, self._refresh_at = key, now + 1.0

    def _invalidate(self) -> None:
        self._cache_key = None

    def _schedule(self, panel: AgentPanel, action: Callable[[], None]) -> None:
        epoch = panel.service.project_snapshot()[0]

        def execute(_context) -> None:
            if panel.service.project_snapshot()[0] != epoch:
                return
            try:
                action()
            except (OSError, ValueError) as exc:
                self._error = str(exc)
            self._invalidate()

        panel.app.schedule_action(execute)

    def _archive(self, panel: AgentPanel, session_ids: tuple[str, ...], archived: bool) -> None:
        blocked = False
        for identifier in session_ids:
            blocked = not panel.service.archive_session(identifier, archived) or blocked
        self._error = "Stop the chat and its subagents before archiving it" if blocked else ""
        self.selected.clear()
        self._invalidate()

    def _prepare_delete(self, identifiers: tuple[str, ...]) -> None:
        rows = {session.id: session for session in self._rows}
        self._confirm_delete = tuple(identifier for identifier in identifiers if identifier in rows)
        self._delete_preview = tuple(
            (rows[identifier].display_title, self._row_labels[identifier][0])
            for identifier in self._confirm_delete[:3]
        )
        self._rename_id = ""

    def _delete(self, panel: AgentPanel, identifiers: tuple[str, ...]) -> None:
        try:
            result = panel.service.delete_sessions(identifiers)
        except (OSError, ValueError) as exc:
            self._error = str(exc)
            return
        TexturePool.evict_file_prefixes(result.cache_directories)
        current_deleted = panel._discard_deleted_ui_state(set(result.deleted_ids))
        if current_deleted:
            restored = panel.service.session_for_current_project()
            panel._switch_session(restored.id)
        for warning in result.warnings:
            panel.app.push_error_message(_T(warning))
        self._confirm_delete = ()
        self._delete_preview = ()
        self.selected.clear()
        self._error = ""
        self._invalidate()

    def _row(self, panel: AgentPanel, session: Session, width: float, row_h: float, gap: float) -> None:
        imgui.push_id(session.id)
        try:
            button_h = max(imgui.get_frame_height(), row_h * .54)
            if self._selection_mode:
                selected = session.id in self.selected
                if self._button("Select", "✓" if selected else "", button_h, row_h, selected=selected):
                    self.selected.symmetric_difference_update((session.id,))
                    self._confirm_delete = ()
                self.control_rects["select:" + session.id] = self.control_rects["Select"]
                imgui.same_line()
            can_open_source = session.id in self._source_available
            title_w = max(1.0, width - (button_h + gap) * (2 if can_open_source else 1))
            if self._selection_mode:
                title_w = max(1.0, title_w - button_h - gap)
            if self._button("Open", "", title_w, row_h):
                identifier = session.id
                self._schedule(panel, lambda: self._open_row(panel, identifier))
            lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
            self.control_rects["row:" + session.id] = lo, hi
            unit = imgui.get_font_size() / 16.0
            split = lo[1] + row_h * .51
            label = session.display_title
            if session.pinned:
                label = _T("Pinned") + " · " + label
            source, updated, path = self._row_labels[session.id]
            full_title, summary, conversation_type = self._row_details[session.id]
            source = _T(source)
            current_id = panel.service.project_snapshot()[1]
            if session.project_id and session.project_id == current_id:
                source += " · " + _T("Current file")
            if session.archived:
                source += " · " + _T("Archived")
            source = _T(_TYPE_LABELS[conversation_type]) + " · " + source
            draw_list = imgui.get_window_draw_list()
            draw_ellipsized_text(draw_list, (lo[0] + 12 * unit, lo[1] + 3 * unit), (hi[0] - 12 * unit, split),
                                label, self._theme.palette.text, (0, .5))
            draw_ellipsized_text(draw_list, (lo[0] + 12 * unit, split), (hi[0] - 12 * unit, hi[1] - 3 * unit),
                                source + " · " + updated, self._theme.palette.text_muted, (0, .5))
            if imgui.is_item_hovered():
                details = [full_title, source]
                if path:
                    details.append(path)
                if summary and summary != full_title:
                    details.append(summary)
                run_state = task_status.RUN_STATES.get(session.run_status)
                details.append(updated + " · " + (task_state_text(run_state) if run_state else _T(session.run_status)))
                self._tooltip("\n".join(details), title=_T("Conversation details"))
            if can_open_source:
                imgui.same_line()
                if self._icon("Source", "common/actions/open_folder", "Open source project", button_h, detail=path):
                    identifier = session.id
                    self._schedule(panel, lambda: self._open_source_row(panel, identifier))
                self.control_rects["source:" + session.id] = self.control_rects["Source"]
            imgui.same_line()
            if self._icon("Actions", "material_symbols/more_horiz", "Conversation actions", button_h):
                self._menu_session = session
                self._menu_anchor = self.control_rects["Actions"]
                self._menu_requested = True
            self.control_rects["actions:" + session.id] = self.control_rects["Actions"]
        finally:
            imgui.pop_id()

    def _draw_context_menu(self, panel: AgentPanel) -> None:
        session = self._menu_session
        if session is None or not (self._menu_requested or imgui.is_popup_open(_ACTIONS_POPUP)):
            return
        can_open_source = session.id in self._source_available
        key = session.id, session.project_id, session.pinned, session.archived, can_open_source, id(self._theme)
        if key != self._menu_key:
            accent = self._theme.palette.text if self._theme.name == "neon" else self._theme.palette.accent
            self._menu_items = [
                MenuItem("pin", "Unpin" if session.pinned else "Pin",
                         "prompt/picker_unpinned" if session.pinned else "prompt/picker_pinned", category_color=accent),
                MenuItem("rename", "Rename", "material_symbols/edit", category_color=accent),
                MenuItem("archive", "Restore chat" if session.archived else "Archive chat",
                         "material_symbols/arrow_back" if session.archived else "material_symbols/folder", category_color=accent),
                MenuItem("delete", "Delete chat", "material_symbols/delete", category_color=self._theme.palette.danger),
            ]
            if can_open_source:
                self._menu_items.append(MenuItem("source", "Open source project",
                    "common/actions/open_folder", category_color=accent))
            self._menu_key = key
        if self._menu_requested:
            imgui.open_popup(_ACTIONS_POPUP)
        self._menu_requested = False
        width, height = ContextMenuRenderer.estimate_popup_size(self._menu_items)
        safe = get_viewport_safe_rect(panel.app.screen_width, panel.app.screen_height, panel.app.screen_scale)
        width = min(width, max(1.0, safe.width))
        height = min(height, max(1.0, safe.height))
        anchor = self._menu_anchor[1]
        position = (max(safe.x_min, min(anchor[0] - width, safe.x_max - width)),
                    max(safe.y_min, min(anchor[1], safe.y_max - height)))
        imgui.set_next_window_pos(position, imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, 0), imgui.Cond.ALWAYS)
        imgui.set_next_window_size_constraints((width, 1), (width, height))
        ContextMenuRenderer.begin_popup_style()
        opened = imgui.begin_popup(_ACTIONS_POPUP, imgui.WindowFlags.NO_MOVE | imgui.WindowFlags.NO_SAVED_SETTINGS)
        try:
            if not opened:
                return
            rectangles: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
            clicked = ContextMenuRenderer.draw_items(self._menu_items, panel.app, item_rects=rectangles)
            self.control_rects.update(("menu:" + name, bounds) for name, bounds in rectangles.items())
            if clicked is not None:
                identifier = session.id
                if clicked.name == "pin":
                    pinned = not session.pinned
                    self._schedule(panel, lambda: panel.service.pin_session(identifier, pinned))
                elif clicked.name == "rename":
                    self._rename_id, self._rename_text = identifier, session.title
                    self._rename_focus = True
                    self._confirm_delete = ()
                elif clicked.name == "archive":
                    archived = not session.archived
                    self._schedule(panel, lambda: self._archive(panel, (identifier,), archived))
                elif clicked.name == "delete":
                    self._prepare_delete((identifier,))
                elif clicked.name == "source":
                    self._schedule(panel, lambda: self._open_source_row(panel, identifier))
                imgui.close_current_popup()
        finally:
            if opened:
                imgui.end_popup()
            ContextMenuRenderer.end_popup_style()

    @staticmethod
    def _source_error(session: Session, current_project_id: str, current_path: str) -> str:
        if not session.project_id:
            return "This conversation is not linked to a Blender file"
        try:
            source_path = Path(session.project_path).expanduser() if session.project_path else None
            if source_path is None or source_path.suffix.lower() != ".blend" or not source_path.is_file():
                return "The original Blender file is unavailable"
            if current_path:
                current = Path(current_path).expanduser()
                if source_path.resolve() == current.resolve() and session.project_id != current_project_id:
                    return "The source file identity does not match this conversation"
        except (OSError, RuntimeError, ValueError):
            return "The original Blender file is unavailable"
        return ""

    def _open_row(self, panel: AgentPanel, session_id: str) -> None:
        if panel.open_history_session(session_id):
            self._close_requested = True

    def _open_source_row(self, panel: AgentPanel, session_id: str) -> None:
        session = panel.service.get_session(session_id)
        if session is None:
            panel.app.push_error_message(_T("This conversation is no longer available"))
            return
        _epoch, current_project_id, current_path = panel.service.project_snapshot()
        if session.project_id and session.project_id == current_project_id:
            return
        error = self._source_error(session, current_project_id, current_path)
        if error:
            panel.app.push_error_message(_T(error))
            return
        self._open_original(panel, session)

    @staticmethod
    def _open_original(panel: AgentPanel, session: Session) -> None:
        try:
            project_handoff.request(session.id, session.project_id, session.project_path,
                                    panel.service.project_snapshot()[0])
            result = bpy.ops.wm.open_mainfile('INVOKE_DEFAULT', filepath=session.project_path,
                                              display_file_selector=False, load_ui=False)
            if 'CANCELLED' in result:
                project_handoff.cancel()
        except (OSError, RuntimeError, ValueError) as error:
            project_handoff.cancel()
            panel.app.push_error_message(_T(str(error)))

    def _draw_filters(self, panel: AgentPanel, width: float, height: float, unit: float) -> None:
        options = [(key, _T(label)) for key, label in _SCOPES]
        current = next(label for key, label in options if key == self.scope)
        gap = imgui.get_style().item_spacing[0]
        archived_label = _T("Show archived")
        archived_w = imgui.calc_text_size(archived_label)[0] + imgui.get_frame_height() + gap
        inline = width >= 460 * unit
        scope_w = max(1.0, width - archived_w - gap * 2) if inline else width
        changed, value = self._scope_dropdown.size(scope_w, height).render(current, options, self.scope)
        if self._scope_dropdown.trigger_rect is not None:
            self.control_rects["scope"] = self._scope_dropdown.trigger_rect
        if changed:
            self.scope = str(value)
            if self.scope == "file" and not self.project_id:
                self.project_id = panel.service.project_snapshot()[1]
            self._filters_changed(panel)
        if inline:
            imgui.same_line()
        changed, archived = Toggle("##HistoryArchived").render(self.include_archived, archived_label)
        self._remember_rect("include_archived")
        if changed:
            self.include_archived = archived
            self._filters_changed(panel)
        if self.scope == "file":
            project_options = [(project.id, _T(project.label) + " · " + _T("{count} total (including archived)").format(count=project.count))
                               for project in self._projects if project.id]
            current = next((label for identifier, label in project_options if identifier == self.project_id),
                           _T("Choose a file"))
            changed, value = self._project_dropdown.size(-1, height).render(current, project_options, self.project_id)
            if self._project_dropdown.trigger_rect is not None:
                self.control_rects["project"] = self._project_dropdown.trigger_rect
            if self._project_dropdown.trigger_hovered:
                path = next((project.path for project in self._projects if project.id == self.project_id), "")
                if path:
                    self._tooltip(path)
            if changed:
                self.project_id = str(value)
                self._filters_changed(panel)
        type_options = [(key, _T(label)) for key, label in _TYPES]
        current_type = next(label for key, label in type_options if key == self.conversation_type)
        type_w = min(width * .42, 200 * unit) if inline else width
        changed, value = self._type_dropdown.size(type_w, height).render(
            current_type, type_options, self.conversation_type)
        if self._type_dropdown.trigger_rect is not None:
            self.control_rects["type"] = self._type_dropdown.trigger_rect
        if changed:
            self.conversation_type = str(value)
            self._filters_changed(panel)
        if inline:
            imgui.same_line()
        changed, self.search, _ = input_field("##HistorySearch", self.search,
            hint=_T("Search titles, summaries and file names"), height=height, unit=unit)
        self._remember_rect("search")
        if changed:
            self.selected.clear()
            self._confirm_delete = ()
            self._reset_scroll = True

    def _footer_height(self, width: float, height: float, gap: float, unit: float) -> float:
        if self._rename_id:
            return height * 2 + gap * 3
        if self._confirm_delete:
            return height * 2 + imgui.get_text_line_height_with_spacing() * (len(self._delete_preview) + 3) + gap * 3
        if self._selection_mode:
            return height * (3 if width < 580 * unit else 2) + gap * 4
        return height + gap * 2

    def _draw_footer(self, panel: AgentPanel, width: float, height: float, unit: float) -> None:
        gap = imgui.get_style().item_spacing[0]
        if self._rename_id:
            _, self._rename_text, _ = input_field("##HistoryRename", self._rename_text,
                hint=_T("Conversation title"), height=height, unit=unit, focus=self._rename_focus)
            self._rename_focus = False
            imgui.begin_disabled(not self._rename_text.strip())
            if self._button("RenameSave", _T("Save"), (width - gap) / 2, height):
                identifier, title = self._rename_id, self._rename_text
                self._schedule(panel, lambda: panel.service.rename_session(identifier, title))
                self._rename_id = ""
            imgui.end_disabled()
            imgui.same_line()
            if self._button("RenameCancel", _T("Cancel"), (width - gap) / 2, height):
                self._rename_id = ""
            return
        if self._confirm_delete:
            imgui.text_wrapped(_T("Permanently delete {count} selected chats and their subagent conversations?").format(count=len(self._confirm_delete)))
            for title, source in self._delete_preview:
                pos = imgui.get_cursor_screen_pos()
                line_h = imgui.get_text_line_height_with_spacing()
                draw_ellipsized_text(imgui.get_window_draw_list(), pos, (pos[0] + width, pos[1] + line_h),
                                    title + " · " + _T(source), self._theme.palette.text_muted, (0, .5))
                imgui.dummy((1, line_h))
            if len(self._confirm_delete) > len(self._delete_preview):
                imgui.text_colored(self._theme.palette.text_muted,
                    _T("And {count} more chats").format(count=len(self._confirm_delete) - len(self._delete_preview)))
            if self._button("ConfirmDelete", _T("Delete permanently"), (width - gap) / 2, height):
                identifiers = self._confirm_delete
                self._schedule(panel, lambda: self._delete(panel, identifiers))
            imgui.same_line()
            if self._button("CancelDelete", _T("Cancel"), (width - gap) / 2, height):
                self._confirm_delete = ()
                self._delete_preview = ()
            return
        if not self._selection_mode:
            if self._button("StartSelection", _T("Select chats"), width, height):
                self._selection_mode = True
            return
        button_w = min(width * .4, 120 * unit)
        pos = imgui.get_cursor_screen_pos()
        draw_ellipsized_text(imgui.get_window_draw_list(), pos, (pos[0] + width - button_w - gap, pos[1] + height),
                            _T("{count} selected").format(count=len(self.selected)), self._theme.palette.text_muted, (0, .5))
        imgui.set_cursor_screen_pos((pos[0] + width - button_w, pos[1]))
        if self._button("EndSelection", _T("Done"), button_w, height):
            self._selection_mode = False
            self.selected.clear()
        narrow = width < 580 * unit
        action_w = (width - gap * (1 if narrow else 3)) / (2 if narrow else 4)
        all_selected = bool(self._rows) and len(self.selected) == len(self._rows)
        if self._button("SelectAll", _T("Deselect all") if all_selected else _T("Select all"), action_w, height):
            self.selected = set() if all_selected else {session.id for session in self._rows}
        imgui.same_line()
        imgui.begin_disabled(not self.selected)
        if self._button("ArchiveSelected", _T("Archive"), action_w, height):
            identifiers = tuple(self.selected)
            self._schedule(panel, lambda: self._archive(panel, identifiers, True))
        if not narrow:
            imgui.same_line()
        if self._button("RestoreSelected", _T("Restore"), action_w, height):
            identifiers = tuple(self.selected)
            self._schedule(panel, lambda: self._archive(panel, identifiers, False))
        imgui.same_line()
        if self._button("DeleteSelected", _T("Delete"), action_w, height):
            self._prepare_delete(tuple(self.selected))
        imgui.end_disabled()

    def draw(self, panel: AgentPanel) -> None:
        self._app = panel.app
        self.window_rect = None
        self.control_rects.clear()
        if self._open_requested:
            self._load_settings(panel)
            panel.app.request_keyboard_focus()
            imgui.open_popup(_POPUP)
            self._open_requested = False
            self._invalidate()
        if not imgui.is_popup_open(_POPUP):
            self._close_requested = False
            panel.app.overlay_manager.invalidate_owner(_OWNER)
            return
        self._styles()
        self._refresh(panel)
        theme = self._theme
        unit = max(.65, imgui.get_font_size() / 16.0)
        safe = get_viewport_safe_rect(panel.app.screen_width, panel.app.screen_height, panel.app.screen_scale)
        size = (max(1.0, min(760 * unit, safe.width - 32 * unit)),
                max(1.0, min(720 * unit, safe.height - 64 * unit)))
        imgui.set_next_window_size(size, imgui.Cond.ALWAYS)
        # Blender draws its T/N bars and other overlap regions after ImGui.
        # Fit to live chrome geometry on every frame, including resize/toggle.
        imgui.set_next_window_pos(center_pos_in_safe(size, safe), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (18 * unit, 16 * unit))
        imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, theme.radius.window)
        imgui.push_style_color(imgui.Col.POPUP_BG, theme.palette.bg_base)
        imgui.push_style_color(imgui.Col.MODAL_WINDOW_DIM_BG, theme.palette.modal_dim)
        flags = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_SAVED_SETTINGS |
                 imgui.WindowFlags.NO_RESIZE | imgui.WindowFlags.NO_COLLAPSE)
        opened = imgui.begin_popup_modal(_POPUP, False, flags)[0]
        try:
            if not opened:
                return
            panel.app.overlay_manager.register_current_window(level=OverlayLevel.MODAL, owner=_OWNER)
            self.window_rect = (*imgui.get_window_pos(), *imgui.get_window_size())
            escape = (imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False)
                      and imgui.is_window_focused(imgui.FocusedFlags.ROOT_AND_CHILD_WINDOWS)
                      and not imgui.is_popup_open(_ACTIONS_POPUP)
                      and self._scope_dropdown.popup_rect is None
                      and self._project_dropdown.popup_rect is None
                      and self._type_dropdown.popup_rect is None)
            if self._close_requested or escape:
                self._close_requested = False
                imgui.close_current_popup()
                return
            height = max(imgui.get_frame_height(), 34 * unit)
            width = imgui.get_content_region_avail()[0]
            header = draw_panel_header(
                panel.app.font_manager, self._header_state, "##ConversationHistoryHeader",
                "Conversation history", "prompt_optimizer/history", unit=1.0, theme=theme,
                close_id="##HistoryClose",
            )
            close_x, close_y, close_width, close_height = header.close_rect
            self.control_rects["Close"] = (close_x, close_y), (close_x + close_width, close_y + close_height)
            if header.closed:
                imgui.close_current_popup()
                return
            imgui.dummy((0, 4 * unit))
            self._draw_filters(panel, width, height, unit)
            self._refresh(panel)
            imgui.text_colored(theme.palette.text_muted, _T("{count} chats").format(count=len(self._rows)))
            gap = imgui.get_style().item_spacing[1]
            footer_h = self._footer_height(width, height, gap, unit)
            if self._error:
                footer_h += imgui.get_text_line_height_with_spacing() * 2
            list_h = max(height * 2, imgui.get_content_region_avail()[1] - footer_h)
            with Box(self._box_style, "##HistoryRows").size(-1, list_h):
                self.control_rects["list"] = tuple(imgui.get_window_pos()), (
                    imgui.get_window_pos()[0] + imgui.get_window_size()[0],
                    imgui.get_window_pos()[1] + imgui.get_window_size()[1])
                if self._reset_scroll:
                    imgui.set_scroll_y(0)
                    self._reset_scroll = False
                row_h = max(62 * unit, imgui.get_text_line_height() * 2 + 14 * unit)
                step = row_h + gap
                first = max(0, int(imgui.get_scroll_y() / step) - 1)
                last = min(len(self._rows), first + math.ceil(list_h / step) + 3)
                origin = imgui.get_cursor_pos_y()
                row_w = imgui.get_content_region_avail()[0]
                if first:
                    imgui.set_cursor_pos_y(origin + first * step)
                for session in self._rows[first:last]:
                    self._row(panel, session, row_w, row_h, imgui.get_style().item_spacing[0])
                if self._rows:
                    imgui.set_cursor_pos_y(origin + len(self._rows) * step)
                    imgui.dummy((1, 1))
                else:
                    imgui.text_wrapped(_T("No conversations match these filters."))
                    if self.scope != "all" or self.conversation_type != "all" or self.search or not self.include_archived:
                        if self._button("ShowAll", _T("View all files and chats"), max(1.0, row_w), height):
                            self.scope, self.search, self.include_archived = "all", "", True
                            self.conversation_type = "all"
                            self._filters_changed(panel)
            self._draw_footer(panel, width, height, unit)
            if self._error:
                imgui.text_wrapped(_T(self._error))
            self._draw_context_menu(panel)
        finally:
            if opened:
                imgui.end_popup()
            imgui.pop_style_color(2)
            imgui.pop_style_var(2)
