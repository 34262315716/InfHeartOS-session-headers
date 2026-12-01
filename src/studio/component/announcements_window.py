"""Current backend announcements in the existing Studio utility-window presentation."""
from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING
import webbrowser

from slimgui import imgui

from .announcements import Announcements, SeenAnnouncements
from ..account.announcements import Announcement, AnnouncementLevel, AnnouncementType, announcement_link
from ..assets.paths import app_data_dir
from ..gui.app.style_scopes import push_button_style, push_shell_window
from ..gui.app.themes.mail import mail_colors
from ..gui.app.themes import get_theme
from ..gui.components.analytics.common import ComponentCanvas, Rect
from ..gui.components.analytics.table import (DataTable, TableCell, TableColumn, TableFilter, TableRow, TableSpec,
                                              TableState)
from ..gui.display_scale import ui_unit
from ..gui.material_symbols import material_icon
from ..gui.overlay_manager import OverlayLevel
from ..gui.panel_header import PanelHeaderAction, PanelHeaderState, draw_panel_header
from ..gui.panel_resize import draw_window_resize_handles
from ..gui.settings_surfaces import draw_settings_surface
from ..gui.widgets import CustomWidgets
from ..gui.window_bounds import clamp_pos, get_viewport_safe_rect
from ...i18n import _T

if TYPE_CHECKING:
    from ..panels.app import AIStudio

_OWNER = "studio:announcements"
_TYPES = {AnnouncementType.NOTICE: "Notice", AnnouncementType.FEATURE: "New features",
          AnnouncementType.MAINTENANCE: "Maintenance", AnnouncementType.BILLING: "Billing",
          AnnouncementType.POLICY: "Policy"}
_LEVELS = {AnnouncementLevel.INFO: "Information", AnnouncementLevel.WARNING: "Warning",
           AnnouncementLevel.IMPORTANT: "Important"}
_TONES = {AnnouncementLevel.INFO: "", AnnouncementLevel.WARNING: "paused", AnnouncementLevel.IMPORTANT: "failed"}
_FLAGS = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_MOVE
          | imgui.WindowFlags.NO_RESIZE | imgui.WindowFlags.NO_BACKGROUND | imgui.WindowFlags.NO_SCROLLBAR
          | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE)


class AnnouncementsWindow:
    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self.service = Announcements(app.state)
        self.seen = SeenAnnouncements(app_data_dir() / "announcements" / "seen.json")
        # Current announcements the user has not seen (important ones: not confirmed); drives the sidebar dot.
        self.unread = 0
        self._unconfirmed: frozenset[int] = frozenset()
        self._read_ids: frozenset[int] = frozenset()
        self._read_origin = ""
        self._tracked_rows: tuple[Announcement, ...] | None = None
        self._launch_pending = False
        self._open_requested = False
        self.visible = False
        self.keyboard_owned = False
        self._focus = False
        self._selected_id: int | None = None
        self._reset_scroll = False
        self._position: tuple[float, float] | None = None
        self._size = (0.0, 0.0)
        self._header_state = PanelHeaderState()
        self._table_state = TableState()
        self._canvas = ComponentCanvas()
        self._cached_rows: tuple[Announcement, ...] | None = None
        self._cached_labels: tuple[str, ...] = ()
        self._cached_read: frozenset[int] = frozenset()
        # Window height that fits the current view; None keeps the full height until the first frame is drawn.
        self._fit_height: float | None = None
        # Size the user dragged the edges to; it replaces the fitted size for the rest of the session.
        self._user_size: tuple[float, float] | None = None
        self._table_spec: TableSpec | None = None
        self._commands: deque[tuple[str, int | str]] = deque()
        self.rect: tuple[float, float, float, float] | None = None
        self.control_rects: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}

    def tick(self) -> None:
        if self.service.sync_origin():
            self._selected_id = None
            self._table_state = TableState()
            self._commands.clear()
            self._tracked_rows = None
            self._open_requested = False
            self.unread, self._unconfirmed, self._read_ids = 0, frozenset(), frozenset()
        while self._commands:
            action, value = self._commands.popleft()
            if action == "refresh":
                self.service.refresh(force=True)
            elif action == "select" and isinstance(value, int):
                self._selected_id = value
                self._reset_scroll = True
                self._read(value)
            elif action == "link" and isinstance(value, str):
                url = announcement_link(value)
                if url:
                    webbrowser.open(url)
            elif action == "confirm" and isinstance(value, int):
                self._confirm(value)
            elif action == "read_all":
                self._read_all()
        if self._read_origin != self.service.origin:
            # One read per launch (and per backend switch); afterwards only the open window reads.
            self._read_origin = self.service.origin
            self._launch_pending = self.service.refresh()
        elif self.visible:
            self.service.refresh()
        rows = self.service.rows
        if rows is None or rows is self._tracked_rows:
            return
        self._tracked_rows = rows
        if not any(row.id == self._selected_id for row in rows):
            self._selected_id = None
        if self.visible:
            self._launch_pending = False
        self._count_unread(rows)
        if self._launch_pending:
            self._launch_pending = False
            self._open_requested = self.unread > 0

    def _count_unread(self, rows: tuple[Announcement, ...]) -> None:
        read = self.seen.ids(self.service.origin)
        self._read_ids = frozenset(row.id for row in rows if row.id in read)
        self.unread = len(rows) - len(self._read_ids)
        self._unconfirmed = frozenset(row.id for row in rows
                                      if row.level is AnnouncementLevel.IMPORTANT and row.id not in read)

    def _read(self, identity: int) -> None:
        """Opening an announcement reads it; an important one waits for its confirmation button."""
        rows = self.service.rows
        if rows is None:
            return
        self.seen.mark(self.service.origin, (row for row in rows
                                             if row.id == identity and row.level is not AnnouncementLevel.IMPORTANT))
        self._count_unread(rows)

    def _read_all(self) -> None:
        rows = self.service.rows
        if rows is None:
            return
        self.seen.mark(self.service.origin, rows)
        self._count_unread(rows)

    def _next_unconfirmed(self, rows: tuple[Announcement, ...]) -> int | None:
        return next((row.id for row in rows if row.id in self._unconfirmed), None)

    def _confirm(self, identity: int) -> None:
        rows = self.service.rows
        if rows is None:
            return
        self.seen.mark(self.service.origin, (row for row in rows if row.id == identity))
        self._count_unread(rows)
        self._selected_id = self._next_unconfirmed(rows)
        self._reset_scroll = True

    def _open_at_launch(self) -> None:
        """Show new announcements once the host draws utility windows, leading with an important one."""
        self._open_requested = False
        rows = self.service.rows
        if self.visible or rows is None:
            return
        self.toggle()
        self._selected_id = self._next_unconfirmed(rows)
        self._reset_scroll = True

    def toggle(self) -> None:
        if self.visible:
            self.close()
        else:
            self.visible = True
            self._focus = True
            self._open_requested = False
            rows = self.service.rows
            if rows is not None:
                self._count_unread(rows)

    def close(self) -> None:
        self.visible = False
        self._commands.clear()
        self.suspend()

    def suspend(self) -> None:
        self.keyboard_owned = False
        self.rect = None
        self.control_rects.clear()
        self.app.overlay_manager.invalidate_owner(_OWNER)

    def shutdown(self) -> None:
        self.service.shutdown()
        self.close()

    def _place(self, unit: float) -> None:
        safe = get_viewport_safe_rect(self.app.screen_width, self.app.screen_height, self.app.screen_scale)
        if self._user_size is not None:
            width, height = self._user_size
        else:
            width = 720 * unit
            height = 560 * unit if self._fit_height is None else max(220 * unit, min(560 * unit, self._fit_height))
        self._size = min(width, safe.width), min(height, safe.height)
        if self._position is None:
            self._position = safe.x_min + (safe.width - self._size[0]) * .5, safe.y_min + (safe.height - self._size[1]) * .5
        self._position = clamp_pos(self._position, self._size, safe)

    def _resize(self, delta: tuple[float, float], edges: tuple[str, ...]) -> None:
        if self._position is None:
            return
        safe = get_viewport_safe_rect(self.app.screen_width, self.app.screen_height, self.app.screen_scale)
        unit = ui_unit(self.app.screen_scale)
        x, y = self._position
        width, height = self._size
        if {"left", "right"}.intersection(edges):
            grow = -delta[0] if "left" in edges else delta[0]
            width = max(min(360 * unit, safe.width), min(safe.width, width + grow))
        if {"top", "bottom"}.intersection(edges):
            grow = -delta[1] if "top" in edges else delta[1]
            height = max(min(220 * unit, safe.height), min(safe.height, height + grow))
        self._user_size = width, height
        self._position = clamp_pos((x + self._size[0] - width if "left" in edges else x,
                                    y + self._size[1] - height if "top" in edges else y), self._user_size, safe)
        self._size = self._user_size

    def draw(self) -> None:
        self.keyboard_owned = False
        self.rect = None
        self.control_rects.clear()
        # The update popup leads: launch news waits behind it and never takes focus from it.
        update_open = self.app.update_window.visible
        if self._open_requested and not update_open:
            self._open_at_launch()
        if not self.visible:
            self.app.overlay_manager.invalidate_owner(_OWNER)
            return
        unit = ui_unit(self.app.screen_scale)
        self._place(unit)
        imgui.set_next_window_pos(self._position, imgui.Cond.ALWAYS)
        imgui.set_next_window_size(self._size, imgui.Cond.ALWAYS)
        if self._focus and not update_open:
            imgui.set_next_window_focus()
            self._focus = False
        scope = push_shell_window()
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (12 * unit, 12 * unit))
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (8 * unit, 8 * unit))
        try:
            shown = imgui.begin("###InfHeartOSAnnouncements", False, _FLAGS)[0]
            try:
                x, y = imgui.get_window_pos()
                width, height = imgui.get_window_size()
                self.rect = x, y, width, height
                colors = mail_colors()
                draw_settings_surface(imgui.get_window_draw_list(), (x, y), (x + width, y + height),
                                      radius=16 * unit, fill=colors.background, edge=colors.border, thickness=unit)
                self.app.overlay_manager.register_current_window(level=OverlayLevel.FLOATING, owner=_OWNER)
                if shown:
                    self.keyboard_owned = bool(imgui.is_window_focused(imgui.FocusedFlags.ROOT_AND_CHILD_WINDOWS))
                    if self.keyboard_owned and imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
                        self.close()
                    else:
                        self._draw_header(unit)
                        if self.visible:
                            self._draw_body(unit)
                            draw_window_resize_handles("##Announcements", self._resize, handle=8 * unit)
            finally:
                imgui.end()
        finally:
            imgui.pop_style_var(2)
            scope.pop()

    def _draw_header(self, unit: float) -> None:
        actions = (PanelHeaderAction("read_all", "material_symbols/task_alt", "Mark all as read", self.unread > 0),
                   PanelHeaderAction("refresh", "history/refresh", "Refresh", not self.service.loading))
        if self._selected_id is not None:
            actions = (PanelHeaderAction("back", "material_symbols/arrow_back", "Announcements"), *actions)
        result = draw_panel_header(self.app.font_manager, self._header_state, "AnnouncementsHeader",
                                   "Announcements", material_icon("campaign"), label="NEWS", actions=actions,
                                   draggable=True, compact=True)
        for key, rect in {"close": result.close_rect, **result.action_rects}.items():
            self.control_rects[key] = (rect[:2], (rect[0] + rect[2], rect[1] + rect[3]))
        if result.action == "back":
            self._selected_id = None
        elif result.action == "refresh":
            self._commands.append(("refresh", 0))
        elif result.action == "read_all":
            self._commands.append(("read_all", 0))
        if result.drag_delta != (0.0, 0.0) and self._position is not None:
            self._position = self._position[0] + result.drag_delta[0], self._position[1] + result.drag_delta[1]
        if result.closed:
            self.close()

    def _draw_body(self, unit: float) -> None:
        fonts = self.app.font_manager
        top = imgui.get_cursor_pos_y()
        bottom = imgui.get_style().window_padding[1]
        # The reader sits on an inset card like the mail reader; the list brings its own table card.
        reading = self._selected_row() is not None
        flags = imgui.ChildFlags.NONE
        if reading:
            colors, origin = mail_colors(), imgui.get_cursor_screen_pos()
            width, height = imgui.get_content_region_avail()
            draw_settings_surface(imgui.get_window_draw_list(), origin, (origin[0] + width, origin[1] + height),
                                  radius=10 * unit, fill=colors.panel, edge=colors.border, thickness=unit)
            imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (12 * unit, 12 * unit))
            flags = imgui.ChildFlags.ALWAYS_USE_WINDOW_PADDING
            bottom += 12 * unit
        imgui.push_font(fonts.medium_font, 13 * unit * fonts.font_scale)
        try:
            shown = imgui.begin_child("##AnnouncementBody", (0, 0), flags, imgui.WindowFlags.NO_BACKGROUND)
            if reading:
                imgui.pop_style_var()
            try:
                if shown:
                    # The window shrinks to fit its content; _place caps it, so a long detail scrolls.
                    self._fit_height = top + self._draw_content(unit) + bottom
            finally:
                imgui.end_child()
        finally:
            imgui.pop_font()

    def _selected_row(self) -> Announcement | None:
        rows = self.service.rows
        return None if rows is None else next((row for row in rows if row.id == self._selected_id), None)

    def _draw_content(self, unit: float) -> float:
        """Draw the current view; returns the child-local height it needs."""
        if self.service.error:
            imgui.push_style_color(imgui.Col.TEXT, get_theme().palette.danger)
            imgui.text_wrapped(_T(self.service.error))
            imgui.pop_style_color()
        if self.service.loading:
            imgui.text_wrapped(_T("Loading announcements..."))
        rows, selected = self.service.rows, self._selected_row()
        if selected is not None:
            self._draw_detail(selected, unit)
            return imgui.get_cursor_pos_y()
        if rows:
            return self._draw_list(rows, unit)
        if rows is not None:
            imgui.text_wrapped(_T("No current announcements"))
        return imgui.get_cursor_pos_y()

    def _draw_list(self, rows: tuple[Announcement, ...], unit: float) -> float:
        labels = tuple(_T(value) for value in (*_TYPES.values(), *_LEVELS.values(), "Title", "Category", "Priority",
            "Read status", "Published", "All", "Unread", "Already read", "{count} unread", "All caught up"))
        if (self._cached_rows is not rows or self._cached_labels != labels or self._cached_read != self._read_ids
                or self._table_spec is None):
            self._cached_rows, self._cached_labels, self._cached_read = rows, labels, self._read_ids
            unread = len(rows) - len(self._read_ids)
            title = _T("{count} unread").format(count=unread) if unread else _T("All caught up")
            self._table_spec = TableSpec(title, (
                TableColumn("title", _T("Title"), 3, 200), TableColumn("type", _T("Category"), 1, 90),
                TableColumn("level", _T("Priority"), 1, 90), TableColumn("read", _T("Read status"), 1, 90),
                TableColumn("date", _T("Published"), 1, 100),
            ), tuple(self._table_row(row) for row in rows),
                filters=(TableFilter("all", _T("All")), TableFilter("unread", _T("Unread")),
                         TableFilter("read", _T("Already read"))),
                filter_label="Read status", external_detail=True, footer_hint="Select an announcement to read",
                summary_label="Showing {visible} / {total}")
        canvas, fonts = self._canvas, self.app.font_manager
        canvas.unit, canvas.font_scale = unit, fonts.font_scale
        canvas.font, canvas.strong_font = fonts.medium_font, fonts.bold_font
        canvas.regions.clear()
        top = imgui.get_cursor_pos_y()
        width, available = imgui.get_content_region_avail()
        natural = DataTable.height(canvas, width, self._table_spec, self._table_state)
        # A user-sized window hands the table its whole height; the auto size fits the rows instead.
        height = max(1.0, available if self._user_size is not None else min(available, natural))
        result = DataTable.draw(canvas, "announcements", Rect(*imgui.get_cursor_screen_pos(), width, height),
                                self._table_spec, self._table_state)
        self._table_state = result.state
        for key, bounds in canvas.regions.items():
            self.control_rects[key] = bounds.pmin, bounds.pmax
        for event in result.events:
            if event.kind == "select":
                self._commands.append(("select", int(event.key)))
        imgui.dummy((width, height))
        # The table's own height, not the space it was given, so a longer list can grow the window again.
        return top + natural

    def _table_row(self, row: Announcement) -> TableRow:
        read = row.id in self._read_ids
        status = (TableCell(_T("Already read"), glyph="mail-open") if read
                  else TableCell(_T("Unread"), tone="running", glyph="pulse"))
        return TableRow(str(row.id), (TableCell(row.title), TableCell(_T(_TYPES[row.type])),
                                      TableCell(_T(_LEVELS[row.level]), tone=_TONES[row.level]), status,
                                      TableCell(row.create_time[:10])), filter_key="read" if read else "unread")

    def _draw_detail(self, row: Announcement, unit: float) -> None:
        if self._reset_scroll:
            imgui.set_scroll_y(0)
            self._reset_scroll = False
        fonts, theme = self.app.font_manager, get_theme()
        imgui.push_font(fonts.bold_font, 20 * unit * fonts.font_scale)
        imgui.text_wrapped(row.title)
        imgui.pop_font()
        status = _T("Unread") if row.id in self._unconfirmed else _T("Already read")
        imgui.push_style_color(imgui.Col.TEXT, mail_colors().muted)
        imgui.text_wrapped(" · ".join((_T(_TYPES[row.type]), _T(_LEVELS[row.level]), row.create_time[:10], status)))
        imgui.pop_style_color()
        imgui.separator()
        imgui.text_wrapped(row.content)
        size = max(1.0, imgui.get_content_region_avail()[0]), max(34 * unit, 24 * unit * fonts.font_scale)
        if row.link_url:
            scope = push_button_style(theme.controls.buttons.default)
            try:
                if CustomWidgets.button(_T("Open announcement link") + "##AnnouncementLink", size, sound_key="switch"):
                    self._commands.append(("link", row.link_url))
                self.control_rects["link"] = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
            finally:
                scope.pop()
        if row.id in self._unconfirmed:
            # An important announcement stays unread, and returns at the next launch, until confirmed.
            scope = push_button_style(theme.controls.buttons.primary)
            try:
                if CustomWidgets.button(_T("I have read this announcement") + "##AnnouncementConfirm", size,
                                        sound_key="switch"):
                    self._commands.append(("confirm", row.id))
                self.control_rects["confirm"] = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
            finally:
                scope.pop()
