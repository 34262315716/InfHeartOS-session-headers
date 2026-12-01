"""Plain multiline text input that shows the IME composition (pinyin) inline.

The native ImGui editor only receives committed characters, so a composing
string would otherwise appear only in the OS candidate window. This input
splices the composition into its display buffer at the caret (display only,
never into the value) and underlines it, like the prompt editors do.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

from slimgui import imgui

from ..core.prompt_wrap import visual_line_ranges


Rect = tuple[tuple[float, float], tuple[float, float]]


class ImeHost(Protocol):
    def ime_preedit_text(self, input_id: int) -> str: ...

    def note_ime_caret(self, input_id: int, cursor_raw: int, preedit: str) -> None: ...

    def publish_ime_preedit_rects(self, rects: Sequence[Rect]) -> None: ...


def char_index(text: str, byte_index: int) -> int:
    return len(text.encode("utf-8")[:max(0, byte_index)].decode("utf-8", errors="ignore"))


def byte_index(text: str, index: int) -> int:
    return len(text[:max(0, index)].encode("utf-8"))


def with_preedit(raw: str, cursor: int, preedit: str) -> str:
    """Display text: the composition sits at the caret and is not part of the value."""
    cursor = max(0, min(cursor, len(raw)))
    return raw[:cursor] + preedit + raw[cursor:]


def display_to_raw(position: int, cursor: int, preedit_len: int) -> int:
    """Map a display index to the value; the composition span collapses onto the caret."""
    if position <= cursor:
        return position
    if position <= cursor + preedit_len:
        return cursor
    return position - preedit_len


def reconcile_edit(raw: str, cursor: int, preedit: str, edited: str) -> tuple[str, int]:
    """Apply a native edit of the display buffer to the value; returns (value, caret)."""
    cursor = max(0, min(cursor, len(raw)))
    display = with_preedit(raw, cursor, preedit)
    if edited == display:
        return raw, cursor
    limit = min(len(display), len(edited))
    prefix = 0
    while prefix < limit and display[prefix] == edited[prefix]:
        prefix += 1
    suffix = 0
    limit -= prefix
    while suffix < limit and display[-(suffix + 1)] == edited[-(suffix + 1)]:
        suffix += 1
    inserted = edited[prefix:len(edited) - suffix]
    start = display_to_raw(prefix, cursor, len(preedit))
    end = max(start, display_to_raw(len(display) - suffix, cursor, len(preedit)))
    value = raw[:start] + inserted + raw[end:]
    return value, start + len(inserted)


@dataclass
class ImeTextInput:
    """One instance per input field: it keeps that field's caret between frames."""

    label: str
    cursor: int = 0
    _value: str = ""
    _preedit: str = ""
    # The composition the native buffer currently holds (it lags by a frame).
    _buffer_preedit: str = ""
    _edited: bool = False
    _rect: Rect = ((0.0, 0.0), (0.0, 0.0))
    _wrap_width: float = 0.0

    def draw(self, app: ImeHost, value: str, size: tuple[float, float],
             flags: int = 0) -> tuple[bool, str]:
        """Draw the input; returns (changed, value). Call ``finish`` after reading the item rect."""
        input_id = imgui.get_id(self.label)
        style = imgui.get_style()
        width = imgui.get_content_region_avail()[0] if size[0] < 0 else size[0]
        # Match InputText's WrapKeepBlanks line index (one FramePadding).
        self._wrap_width = max(1.0, width - style.frame_padding[0] - style.scrollbar_size)
        self.cursor = max(0, min(self.cursor, len(value)))
        self._value = value
        self._edited = False
        self._preedit = app.ime_preedit_text(input_id)
        display = with_preedit(value, self.cursor, self._preedit)
        if flags & imgui.InputTextFlags.READ_ONLY:
            # SlimGUI's read-only callback exposes a borrowed buffer: never rewrite it.
            imgui.input_text_multiline(self.label, display, size, flags)
        else:
            flags |= imgui.InputTextFlags.CALLBACK_EDIT | imgui.InputTextFlags.CALLBACK_ALWAYS
            imgui.input_text_multiline(self.label, display, size, flags, self._callback(display))
        self._rect = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        if imgui.is_item_active():
            app.note_ime_caret(input_id, self.cursor, self._preedit)
        else:
            self._buffer_preedit = ""
        return self._edited, self._value

    def finish(self, app: ImeHost) -> None:
        """Underline the composition; samples the editor scroll, so it moves LastItem."""
        if not self._preedit:
            return
        pmin, pmax = self._rect
        scroll_y = 0.0
        if imgui.begin_child(self.label, (max(1.0, pmax[0] - pmin[0]), max(1.0, pmax[1] - pmin[1]))):
            scroll_y = imgui.get_scroll_y()
        imgui.end_child()
        display = with_preedit(self._value, self.cursor, self._preedit)
        app.publish_ime_preedit_rects(preedit_rects(
            display, self.cursor, len(self._preedit), self._wrap_width,
            lambda text: imgui.calc_text_size(text)[0],
            (pmin[0] + imgui.get_style().frame_padding[0], pmin[1] + imgui.get_style().frame_padding[1] - scroll_y),
            imgui.get_text_line_height(),
        ))

    def _callback(self, display: str) -> Callable[[imgui.InputTextCallbackData], int]:
        def callback(data: imgui.InputTextCallbackData) -> int:
            if data.event_flag & imgui.InputTextFlags.CALLBACK_EDIT:
                # The edit applies to the buffer drawn last frame, which may
                # still hold a composition that has just been committed.
                self._value, self.cursor = reconcile_edit(self._value, self.cursor, self._buffer_preedit, data.buf)
                self._preedit = self._buffer_preedit = ""
                self._edited = True
                _replace_buffer(data, self._value, self.cursor)
                return 0
            if data.buf != display:
                # The active editor keeps its own buffer; resync it when the
                # composition appears, changes, or ends.
                _replace_buffer(data, display, self.cursor + len(self._preedit))
            self._buffer_preedit = self._preedit
            position = char_index(data.buf, data.cursor_pos)
            self.cursor = display_to_raw(position, self.cursor, len(self._preedit))
            return 0
        return callback


def _replace_buffer(data: imgui.InputTextCallbackData, text: str, caret: int) -> None:
    if data.buf != text:
        data.delete_chars(0, data.buf_text_len)
        data.insert_chars(0, text)
    data.cursor_pos = byte_index(text, caret)
    data.selection_start = data.selection_end = data.cursor_pos


def preedit_rects(display: str, start: int, length: int, wrap_width: float,
                  measure: Callable[[str], float], origin: tuple[float, float],
                  line_height: float) -> tuple[Rect, ...]:
    """Screen rects of the composition span, one per wrapped visual line."""
    if length <= 0:
        return ()
    end = start + length
    rects: list[Rect] = []
    for row, (line_start, line_end) in enumerate(visual_line_ranges(display, wrap_width, measure)):
        lo, hi = max(line_start, start), min(line_end, end)
        if lo >= hi:
            continue
        top = origin[1] + row * line_height
        rects.append(((origin[0] + measure(display[line_start:lo]), top),
                      (origin[0] + measure(display[line_start:hi]), top + line_height)))
    return tuple(rects)
