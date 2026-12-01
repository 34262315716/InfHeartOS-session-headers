"""The right-click menu of an editable prompt (the Agent composer, generation prompts).

Cut, Copy, Paste and Select all, then the card actions on the selected text.
The menu freezes the draft, the selection and the clipboard when it opens; an
item applies only if the draft is still what it froze, and edits go through
the editor's own write path (its undo history and reference mentions).

Copy and Cut keep reference mentions as their raw markers, as Ctrl/Cmd+C does
in these editors, so pasting them back restores the references.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

from slimgui import imgui

from ...i18n import _T
from ..gui.tooltip import request_item_tooltip
from .prompt_inputs import PromptTarget

if TYPE_CHECKING:
    from ..assets.prompt_projection import PromptProjection


Rect = tuple[tuple[float, float], tuple[float, float]]


@dataclass(frozen=True)
class TextMenuSnapshot:
    """The draft, its raw selection and its caret when the menu opened."""

    text: str
    start: int
    end: int
    cursor: int

    @property
    def selected(self) -> str:
        return self.text[self.start:self.end]


@dataclass(frozen=True)
class TextEdit:
    text: str
    cursor: int


def snapshot_of(target: PromptTarget) -> TextMenuSnapshot:
    text = str(target.read())
    span = target.selection_range()
    caret = target.cursor()
    # A prompt that was never focused has no caret yet: paste goes at the end.
    cursor = len(text) if caret is None else max(0, min(int(caret), len(text)))
    if span and span[0] != span[1]:
        start, end = sorted((max(0, min(int(span[0]), len(text))), max(0, min(int(span[1]), len(text)))))
        return TextMenuSnapshot(text, start, end, cursor)
    return TextMenuSnapshot(text, cursor, cursor, cursor)


def cut_edit(snapshot: TextMenuSnapshot) -> TextEdit | None:
    if snapshot.start == snapshot.end:
        return None
    return TextEdit(snapshot.text[:snapshot.start] + snapshot.text[snapshot.end:], snapshot.start)


def paste_edit(snapshot: TextMenuSnapshot, pasted: str) -> TextEdit | None:
    """Replace the selection, or insert at the caret, with the clipboard text."""
    if not pasted:
        return None
    text = snapshot.text[:snapshot.start] + pasted + snapshot.text[snapshot.end:]
    return TextEdit(text, snapshot.start + len(pasted))


def shortcut(key: str) -> str:
    return ("⌘ " if imgui.get_io().config_mac_osx_behaviors else "Ctrl + ") + key


def draw_prompt_menu_selection(label: str, projection: PromptProjection, rect: Rect,
                               snapshot: TextMenuSnapshot) -> None:
    """Paint the frozen range after a multiline input loses focus to its menu."""
    if projection.raw_text != snapshot.text:
        return
    start = projection.raw_to_display(snapshot.start, "left")
    end = projection.raw_to_display(snapshot.end, "right")
    if start >= end:
        return

    (x, y), (right, bottom) = rect
    pad_x, pad_y = imgui.get_style().frame_padding
    # Append to the input's existing child to use its live scroll, scissor and
    # z-order. The same frame size keeps the child geometry unchanged.
    visible = imgui.begin_child(label, (right - x, bottom - y), imgui.ChildFlags.NAV_FLATTENED)
    try:
        if not visible:
            return
        draw_list = imgui.get_window_draw_list()
        clip_min, clip_max = draw_list.get_clip_rect_min(), draw_list.get_clip_rect_max()
        text = projection.display_text
        x += pad_x
        y += pad_y - imgui.get_scroll_y()
        height = imgui.get_font_size()
        newline_width = int(imgui.calc_text_size(" ")[0] * 0.5)
        color = imgui.get_color_u32(imgui.Col.TEXT_SELECTED_BG, 0.6)
        for row, (line_start, line_end) in enumerate(projection.display_lines()):
            top = y + row * height
            if line_start >= end or top >= clip_max[1]:
                break
            if line_end < start or top + height <= clip_min[1]:
                continue
            lo, hi = max(start, line_start), min(end, line_end)
            left = x + imgui.calc_text_size(text[line_start:lo])[0]
            width = imgui.calc_text_size(text[lo:hi])[0]
            if line_end < end:
                width += newline_width
            low = max(left, clip_min[0]), max(top, clip_min[1])
            high = min(left + width, clip_max[0]), min(top + height, clip_max[1])
            if low[0] < high[0] and low[1] < high[1]:
                draw_list.add_rect_filled(low, high, color)
    finally:
        imgui.end_child()


class PromptTextMenu:
    """One editor's right-click menu; draw it every frame after the editor."""

    def __init__(self, ident: str) -> None:
        self._popup = "##PromptTextMenu:" + ident
        self._snapshot: TextMenuSnapshot | None = None
        self._clipboard = ""

    @property
    def open(self) -> bool:
        return self._snapshot is not None

    def draw(self, target: PromptTarget, *, read_clipboard: Callable[[], str],
             write_clipboard: Callable[[str], None], select: Callable[[int, int], None],
             card_items: Callable[[TextMenuSnapshot], None] | None = None,
             over_reference: bool = False) -> TextMenuSnapshot | None:
        """Open on a right-click over ``target`` (its editor's child window counts), then draw.

        ``over_reference``: the pointer is on a reference chip, which keeps its own menu.
        Return the frozen range while the popup and its source are still current.
        """
        hovered = imgui.is_window_hovered(imgui.HoveredFlags.CHILD_WINDOWS
                                          | imgui.HoveredFlags.ALLOW_WHEN_BLOCKED_BY_ACTIVE_ITEM)
        if (hovered and not over_reference and not target.read_only and imgui.is_mouse_clicked(imgui.MouseButton.RIGHT)
                and target.contains(tuple(imgui.get_mouse_pos())) and target.valid()):
            self._snapshot = snapshot_of(target)
            self._clipboard = read_clipboard()
            imgui.open_popup(self._popup)
        if not imgui.begin_popup(self._popup):
            self._snapshot = None
            return None
        try:
            snapshot = self._snapshot
            if snapshot is None:
                imgui.close_current_popup()
                return None
            current = target.valid() and str(target.read()) == snapshot.text
            selected = current and snapshot.start != snapshot.end
            if imgui.menu_item(_T("Cut"), shortcut("X"), False, selected)[0]:
                write_clipboard(snapshot.selected)
                edit = cut_edit(snapshot)
                if edit is not None:
                    target.write(edit.text, edit.cursor)
            if imgui.menu_item(_T("Copy"), shortcut("C"), False, selected)[0]:
                write_clipboard(snapshot.selected)
                select(snapshot.start, snapshot.end)
            pasted = self._clipboard
            if imgui.menu_item(_T("Paste"), shortcut("V"), False, current and bool(pasted))[0]:
                edit = paste_edit(snapshot, pasted)
                if edit is not None:
                    target.write(edit.text, edit.cursor)
            if not pasted and imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
                request_item_tooltip(_T("The clipboard has no text"))
            if imgui.menu_item(_T("Select all"), shortcut("A"), False, current and bool(snapshot.text))[0]:
                select(0, len(snapshot.text))
            if card_items is not None:
                imgui.separator()
                card_items(snapshot if current else TextMenuSnapshot("", 0, 0, 0))
        finally:
            imgui.end_popup()
        if selected and imgui.is_popup_open(self._popup):
            return snapshot
        return None
