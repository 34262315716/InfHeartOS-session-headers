"""The task list as a drawer above the composer (chat readability P4).

Long Agent task lists used to live only in a hover card that shrank steps and
cut them to fit the screen. The drawer opens from the activity row above the
composer: one line per step (state icon and a short title), a step opens to
its whole text, the current step opens and scrolls into view, and the text
can be selected and copied. The activity island and the speaker status open
the same drawer. Its open state is remembered by the Agent config.

``short_title`` is pure; ``TaskDrawer`` draws with ImGui.
"""
from __future__ import annotations

from slimgui import imgui

from .selectable_text import SelectablePlainText
from ...gui.app.themes import get_theme
from ...gui.paint import draw_ellipsized_text, draw_smooth_rect_filled
from ...gui.scene_surfaces import scene_button
from ...gui.task_status_text import task_state_text
from ...gui.tooltip import request_item_tooltip
from ... import task_status
from ....i18n import _T

# Separators after which a step's title ends: the model writes "S1 穿模清零：爪尖…".
_TITLE_SEPARATORS = ("：", ": ", " — ", " - ", "；", "; ")
_TITLE_MAX_CHARS = 28
_DETAIL_MIN_EXTRA = 6
# Of the conversation area, the drawer takes at most this share; longer lists scroll inside it.
MAX_SHARE = .45
STATE_WORDS = {"pending": task_status.QUEUED, "in_progress": task_status.WORKING,
               "completed": task_status.COMPLETED, "cancelled": task_status.CANCELLED,
               "failed": task_status.FAILED}


def short_title(content: str) -> tuple[str, str]:
    """A step's short title and the rest of its text ("" when the title is all of it).

    The title is the text before the first separator when that part is short;
    otherwise the step's first words, up to about 28 characters. The rest is
    shown when the step opens; the whole text is always one click away.
    """
    text = " ".join(str(content or "").split())
    if not text:
        return "", ""
    cut = min((index for index in (text.find(mark) for mark in _TITLE_SEPARATORS) if index > 0), default=-1)
    if 0 < cut <= _TITLE_MAX_CHARS:
        head = text[:cut].rstrip()
        rest = text[cut:].lstrip("：:;；—- ").strip()
        return head, rest
    if len(text) <= _TITLE_MAX_CHARS + _DETAIL_MIN_EXTRA:
        return text, ""
    space = text.rfind(" ", 0, _TITLE_MAX_CHARS + 1)
    head = text[:space] if space > _TITLE_MAX_CHARS // 2 else text[:_TITLE_MAX_CHARS]
    return head.rstrip() + "…", text


def current_index(steps) -> int:
    """The step in progress, else the first pending one, else the last."""
    for wanted in ("in_progress", "pending"):
        for index, step in enumerate(steps):
            if step.status == wanted:
                return index
    return max(0, len(steps) - 1)


def _draw_state_mark(dl, center, radius, status, palette) -> None:
    """A step's state as a small drawn mark: done, current, open, cancelled or failed."""
    x, y = center
    u32 = imgui.get_color_u32
    if status == "completed":
        dl.add_circle_filled(center, radius, u32((*palette.success[:3], .9)), 20)
        stroke = max(1.5, radius * .28)
        dl.add_line((x - radius * .45, y + radius * .02), (x - radius * .1, y + radius * .38), u32(palette.bg_base), stroke)
        dl.add_line((x - radius * .1, y + radius * .38), (x + radius * .5, y - radius * .35), u32(palette.bg_base), stroke)
    elif status == "in_progress":
        dl.add_circle(center, radius, u32((*palette.accent[:3], .35)), 20, max(1.5, radius * .3))
        start = imgui.get_time() * 4.0
        dl.path_arc_to(center, radius, start, start + 2.2, 12)
        dl.path_stroke(u32(palette.accent), 0, max(1.5, radius * .3))
    elif status == "failed":
        dl.add_circle_filled(center, radius, u32((*palette.danger[:3], .9)), 20)
        dl.add_line((x, y - radius * .5), (x, y + radius * .1), u32(palette.bg_base), max(1.5, radius * .28))
        dl.add_circle_filled((x, y + radius * .42), radius * .14, u32(palette.bg_base), 8)
    elif status == "cancelled":
        dl.add_circle(center, radius, u32(palette.text_muted), 20, max(1.2, radius * .2))
        dl.add_line((x - radius * .45, y), (x + radius * .45, y), u32(palette.text_muted), max(1.2, radius * .2))
    else:
        dl.add_circle(center, radius, u32(palette.text_muted), 20, max(1.2, radius * .2))


def checklist_text(steps) -> str:
    """The whole list as plain text, as "Copy" puts it on the clipboard."""
    marks = {"completed": "[x]", "in_progress": "[>]", "cancelled": "[-]", "failed": "[!]"}
    return "\n".join(f"{marks.get(step.status, '[ ]')} {index}. {' '.join(step.content.split())}"
                     for index, step in enumerate(steps, 1))


class TaskDrawer:
    """The drawer's state for one panel; the open state is persisted by its owner."""

    def __init__(self) -> None:
        self.open = False
        self.rect: tuple[tuple[float, float], tuple[float, float]] | None = None
        self.control_rects: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
        self._session_id = ""
        self._expanded: set[str] = set()
        self._followed = ""
        self._scroll_to = ""
        self._texts: dict[str, SelectablePlainText] = {}
        self._heights: dict[tuple, float] = {}
        # Chats whose task list already opened on its own, so it does not reopen after a close.
        self._auto_opened: set[str] = set()

    def reset_for(self, session_id: str) -> None:
        """Another chat: forget which steps were opened by hand."""
        if session_id != self._session_id:
            self._session_id = session_id
            self._expanded.clear()
            self._followed = ""
            self._texts.clear()
            self._heights.clear()

    def auto_open(self, session_id: str, steps, closed_by_user: set[str]) -> bool:
        """Open once when a chat's task list appears; not in a chat where the user closed it.

        Returns True when this call opened the drawer (the owner persists that).
        """
        if self.open or not steps or session_id in closed_by_user or session_id in self._auto_opened:
            return False
        self._auto_opened.add(session_id)
        self.reveal()
        return True

    def reveal(self) -> None:
        """Open the drawer at the current step (the island and the speaker status call this)."""
        self.open = True
        self._followed = ""

    @staticmethod
    def header_height() -> float:
        return max(30.0, imgui.get_text_line_height() + 12.0)

    @staticmethod
    def row_height() -> float:
        return max(28.0, imgui.get_text_line_height() + 10.0)

    @staticmethod
    def preview_height() -> float:
        return imgui.get_text_line_height() + 4.0

    def _shows_preview(self, step) -> bool:
        """A step not done yet shows one line of its detail without being opened."""
        return step.status not in {"completed", "cancelled"} and bool(self._detail_text(step))

    def content_height(self, steps, width: float) -> float:
        """Header plus every row, with opened steps' detail measured at ``width``."""
        rows = self.header_height() + 12.0
        detail_width = max(40.0, width - 52.0)
        for step in steps:
            rows += self.row_height()
            if self._is_open(step):
                rows += self._detail_view(step).prepare(self._detail_text(step), detail_width) + 6.0
            elif self._shows_preview(step):
                rows += self.preview_height()
        return rows

    def height(self, steps, width: float, available: float) -> float:
        """The drawer's height: all rows, or ``MAX_SHARE`` of ``available`` with a scrollbar."""
        if not self.open or not steps:
            return 0.0
        return min(self.content_height(steps, width), max(self.header_height() * 3, available * MAX_SHARE))

    def _key(self, step) -> str:
        return step.identifier or step.content

    def _is_open(self, step) -> bool:
        return self._key(step) in self._expanded

    @staticmethod
    def _detail_text(step) -> str:
        title, rest = short_title(step.content)
        return rest or (step.content if title.endswith("…") else "")

    def _detail_view(self, step) -> SelectablePlainText:
        key = self._key(step)
        view = self._texts.get(key)
        if view is None:
            view = self._texts[key] = SelectablePlainText()
        return view

    def _follow_current(self, steps) -> None:
        """Open the current step when it changes, and scroll it into view."""
        if not steps:
            return
        current = steps[current_index(steps)]
        key = self._key(current)
        if key != self._followed:
            if self._followed:
                self._expanded.discard(self._followed)
            self._followed = key
            if self._detail_text(current):
                self._expanded.add(key)
            self._scroll_to = key

    def draw(self, app, steps, *, height: float, selection_controller=None, selection_scope=()) -> bool:
        """Draw at the cursor in ``height``; returns True when the user closed it."""
        theme = get_theme()
        palette = theme.palette
        width = max(1.0, imgui.get_content_region_avail()[0])
        origin = tuple(imgui.get_cursor_screen_pos())
        self.rect = (origin, (origin[0] + width, origin[1] + height))
        toggle = self.control_rects.get("toggle")
        self.control_rects.clear()
        if toggle is not None:
            self.control_rects["toggle"] = toggle
        self._follow_current(steps)
        dl = imgui.get_window_draw_list()
        draw_smooth_rect_filled(dl, *self.rect, imgui.get_color_u32(palette.surface_raised),
                                theme.radius.control_inner, target="surfaces")
        closed = False
        header = self.header_height()
        unit = max(.65, imgui.get_font_size() / 20.)
        done = sum(step.status == "completed" for step in steps)
        imgui.push_font(app.font_manager.bold_font, imgui.get_font_size())
        try:
            draw_ellipsized_text(dl, (origin[0] + 12.0, origin[1]), (origin[0] + width * .6, origin[1] + header),
                                 _T("Task list") + f"  {done}/{len(steps)}", palette.text, (0., .5))
        finally:
            imgui.pop_font()
        tile = min(header - 6.0, 28.0 * unit)
        imgui.set_cursor_screen_pos((origin[0] + width - 2 * tile - 10.0, origin[1] + (header - tile) * .5))
        if scene_button("##TaskDrawerCopy", icon="context_menu/clipboard", size=(tile, tile), unit=unit, kind="tile"):
            imgui.set_clipboard_text(checklist_text(steps))
            app.push_success_message(_T("Copied to clipboard"))
        self.control_rects["copy"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        if imgui.is_item_hovered():
            request_item_tooltip(_T("Copy the task list"))
        imgui.same_line(spacing=4.0)
        if scene_button("##TaskDrawerClose", icon="material_symbols/expand_more", size=(tile, tile), unit=unit,
                        kind="tile"):
            closed = True
        self.control_rects["close"] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        if imgui.is_item_hovered():
            request_item_tooltip(_T("Collapse"))
        imgui.set_cursor_screen_pos((origin[0], origin[1] + header))
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (6.0, 4.0))
        try:
            if imgui.begin_child("##TaskDrawerSteps", (width, max(1.0, height - header - 4.0)),
                                 window_flags=imgui.WindowFlags.NO_BACKGROUND):
                self._draw_steps(app, steps, selection_controller, selection_scope)
            imgui.end_child()
        finally:
            imgui.pop_style_var()
        # End exactly ``height`` below the top: ImGui needs an item to grow the
        # window, and the item's spacing is taken out of the drawer's own height.
        spacing = imgui.get_style().item_spacing[1]
        imgui.set_cursor_screen_pos((origin[0], origin[1] + max(0.0, height - spacing)))
        imgui.dummy((0.0, 0.0))
        return closed

    def _draw_steps(self, app, steps, selection_controller, selection_scope) -> None:
        palette = get_theme().palette
        width = max(1.0, imgui.get_content_region_avail()[0])
        row = self.row_height()
        line = imgui.get_text_line_height()
        icon_side = min(row - 8.0, line)
        current = current_index(steps)
        for index, step in enumerate(steps):
            key = self._key(step)
            title, _rest = short_title(step.content)
            detail = self._detail_text(step)
            imgui.push_id(key)
            try:
                lo = tuple(imgui.get_cursor_screen_pos())
                clicked = imgui.invisible_button("##step", (width, row))
                hi = (lo[0] + width, lo[1] + row)
                hovered = imgui.is_item_hovered()
                self.control_rects["step:" + str(index)] = (lo, hi)
                dl = imgui.get_window_draw_list()
                if hovered:
                    draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(palette.surface_hovered), 8.0,
                                            target="controls")
                status = step.status
                _draw_state_mark(dl, (lo[0] + 6.0 + icon_side * .5, (lo[1] + hi[1]) * .5), icon_side * .42,
                                 status, palette)
                text_left = lo[0] + 14.0 + icon_side
                word = task_state_text(STATE_WORDS["in_progress"]) if index == current and status == "in_progress" else ""
                word_width = imgui.calc_text_size(word)[0] + 8.0 if word else 0.0
                color = palette.text_muted if status in {"completed", "cancelled"} else palette.text
                truncated = draw_ellipsized_text(dl, (text_left, lo[1]), (hi[0] - 8.0 - word_width, hi[1]),
                                                 f"{index + 1}. {title}", color, (0., .5))
                if word:
                    draw_ellipsized_text(dl, (hi[0] - 8.0 - word_width, lo[1]), (hi[0] - 6.0, hi[1]), word,
                                         palette.accent, (1., .5))
                if hovered and truncated and not detail:
                    request_item_tooltip(step.content)
                if clicked and detail:
                    if key in self._expanded:
                        self._expanded.discard(key)
                    else:
                        self._expanded.add(key)
                if key == self._scroll_to:
                    imgui.set_scroll_here_y(.35)
                    self._scroll_to = ""
                if key in self._expanded and detail:
                    imgui.set_cursor_screen_pos((text_left, hi[1]))
                    self._detail_view(step).draw(
                        detail, max(40.0, width - (text_left - lo[0]) - 14.0), palette.text_muted,
                        selection_controller=selection_controller,
                        selection_key=(*selection_scope, "task", key))
                    imgui.dummy((0.0, 6.0))
                elif self._shows_preview(step):
                    # One line of the step's detail, visible without opening it.
                    preview_lo = (text_left, hi[1])
                    preview_hi = (lo[0] + width - 8.0, hi[1] + self.preview_height())
                    imgui.set_cursor_screen_pos((lo[0], hi[1]))
                    if imgui.invisible_button("##preview", (width, self.preview_height())):
                        self._expanded.add(key)
                    over = imgui.is_item_hovered()
                    cut = draw_ellipsized_text(dl, preview_lo, (preview_hi[0], preview_hi[1] - 4.0),
                                               " ".join(detail.split()), palette.text_muted, (0., .5))
                    if over and cut:
                        request_item_tooltip(step.content)
            finally:
                imgui.pop_id()
