"""Plain read-only conversation text that can be selected and copied like a reply.

Thinking, plan feedback, errors, questions and answers, the task checklist,
subagent notes and runtime notices used ``imgui.text_wrapped``, which draws
text that cannot be selected. This view wraps with the shared prompt wrapper,
keeps a ``SelectionDocument`` for its lines and hands pointer gestures to the
conversation's ``TextSelectionController``: drag, double and triple click,
Ctrl/Cmd+C and the right-click Copy / Select all menu behave as in replies.
"""
from __future__ import annotations

from slimgui import imgui

from ..text_selection import SelectionDocument, SelectionRun
from ...core.prompt_wrap import visual_line_ranges


def plain_selection_document(text: str, lines, line_height: float, measure) -> SelectionDocument:
    """One run per visual line; offsets index ``text`` directly (newlines included)."""
    runs = []
    for row, (start, end) in enumerate(lines):
        advances = tuple(measure(text[start:index]) for index in range(start, end + 1))
        runs.append(SelectionRun(start, end, 0.0, row * line_height, line_height, advances))
    return SelectionDocument(text, tuple(runs))


class SelectablePlainText:
    """Wrapped plain text whose layout is cached per text, width, font and size."""

    def __init__(self) -> None:
        self._signature = None
        self._lines: tuple[tuple[int, int], ...] = ()
        self.document = SelectionDocument("", ())
        self.height = 0.0

    def prepare(self, text: str, width: float) -> float:
        width = max(1.0, float(width))
        signature = (text, width, imgui.get_font(), imgui.get_font_size())
        if signature != self._signature:
            self._signature = signature
            measure = lambda value: imgui.calc_text_size(value)[0]
            self._lines = tuple(visual_line_ranges(text, width, measure)) or ((0, 0),)
            line_height = imgui.get_text_line_height()
            self.document = plain_selection_document(text, self._lines, line_height, measure)
            self.height = len(self._lines) * line_height
        return self.height

    def draw(self, text: str, width: float, color, *, selection_controller=None, selection_key=None) -> None:
        """Draw at the cursor and advance it by the text's height."""
        self.prepare(text, width)
        origin = tuple(imgui.get_cursor_screen_pos())
        cursor = tuple(imgui.get_cursor_pos())
        line_height = imgui.get_text_line_height()
        imgui.dummy((width, self.height))
        if imgui.is_item_visible():
            dl = imgui.get_window_draw_list()
            u32 = imgui.color_convert_float4_to_u32(color) if not isinstance(color, int) else color
            for row, (start, end) in enumerate(self._lines):
                if start < end:
                    dl.add_text((origin[0], origin[1] + row * line_height), u32, text[start:end])
            if selection_controller is not None:
                selection_controller.interact(selection_key, self.document, origin, width, self.height)
                selection_controller.paint(selection_key, self.document, origin)
        imgui.set_cursor_pos((cursor[0], cursor[1] + self.height))
