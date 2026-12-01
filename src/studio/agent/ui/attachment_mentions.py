"""Genesis attachment references: stable identity, atomic editing, and a picker."""

from __future__ import annotations

from pathlib import Path
from functools import lru_cache
import colorsys
from math import cos, sin, pi
from typing import TYPE_CHECKING

from slimgui import imgui

from ...gui.hover_media import HoverMedia, draw_media_hover
from ...gui.tooltip import HoverRect, request_item_tooltip

from .attachment_badge import attachment_badge_label, attachment_badge_padding, attachment_badge_span, draw_attachment_badge
from .chat_palette import chat_visuals
from ..attachment_inputs import CapturePlaceholder, attachment_input, pending_attachment_payload
from ..attachment_references import ATTACHMENT_REFERENCE_PATTERN, attachment_reference_token, attachment_reference_label
from ...assets.prompt_projection import (
    PromptInlineToken, PromptProjection, reconcile_display_edit,
    copy_raw_selection, with_ime_preedit, wrap_atomic_projection,
)
from ...profiler import profile
from ...gui.overlay_manager import OverlayLevel
from ...gui.asset_drag import get_asset_drag
from ...gui.asset_drag_payload import ASSET_DRAG_PAYLOAD_TYPE
from ...gui import mention_picker as mp
from ...gui.paint import draw_smooth_rect, draw_smooth_rect_filled
from ...gui.part_hover import draw_part_hover
from ...gui.texture import TexturePool
from ...gui.widgets import CustomWidgets
from ...local_references.focus_hover import focus_hover_media, reference_hover_media
from ....i18n import _T

if TYPE_CHECKING:
    from ...panels.app import AIStudio


_REFERENCE = ATTACHMENT_REFERENCE_PATTERN
_KIND_LABELS = {"model": "Model", "image": "Image", "video": "Video", "audio": "Audio", "directory": "Folder", "group": "Resource group"}


@lru_cache(maxsize=256)
def _mention_rgb(kind, ordinal):
    # Match generation references' golden-angle colors, with a separate model sequence.
    sequence = ordinal + {"image": 0, "audio": 997, "video": 1999, "model": 2999}.get(kind, 3997)
    return colorsys.hsv_to_rgb(((sequence * 137.50776405003785) % 360.0) / 360.0, 0.58, 0.98)


def attachment_kind_label(item) -> str:
    if item.local_reference:
        return _T({"surface": "Surface", "material": "Material"}.get(item.local_reference.get("kind"), "Local"))
    return _T(_KIND_LABELS.get(item.media_kind, "File"))


def attachment_source_label(item) -> str:
    if item.source_object:
        return _T("Scene snapshot: %s") % item.source_object
    if item.source_asset_id:
        return _T("Asset library")
    return _T("Original file")


def _char_index(text, byte_index):
    return len(text.encode("utf-8")[:max(0, byte_index)].decode("utf-8", errors="ignore"))


def _byte_index(text, char_index):
    return len(text[:max(0, char_index)].encode("utf-8"))


def _edit_span(before, after):
    def units(text):
        result, cursor = [], 0
        for match in _REFERENCE.finditer(text):
            result.extend(text[cursor:match.start()])
            result.append(match.group(0))
            cursor = match.end()
        result.extend(text[cursor:])
        return result

    # Token prefixes often match even when their IDs differ. Compare complete
    # references as indivisible units so an insertion never starts inside an ID.
    old_units, new_units = units(before), units(after)
    start = 0
    while start < min(len(old_units), len(new_units)) and old_units[start] == new_units[start]:
        start += 1
    suffix = 0
    while (suffix < min(len(old_units), len(new_units)) - start
           and old_units[-suffix - 1] == new_units[-suffix - 1]):
        suffix += 1
    raw_start = sum(map(len, old_units[:start]))
    raw_end = sum(map(len, old_units[:len(old_units) - suffix]))
    return raw_start, raw_end, "".join(new_units[start:len(new_units) - suffix])


def _merge_deferred_edit(before, inserted, typed, cursor):
    """Keep a captured attachment insertion when the native buffer also changed."""
    program_start, program_end, program_text = _edit_span(before, inserted)
    live_start, live_end, live_text = _edit_span(before, typed)
    delta = len(program_text) - (program_end - program_start)
    cursor_offset = max(0, min(cursor - live_start, len(live_text)))
    if live_start >= program_end:
        start, end = live_start + delta, live_end + delta
    elif live_end <= program_start:
        start, end = live_start, live_end
    else:
        # Preserve the captured reference, but honor the complete native
        # selection on both sides of it rather than retaining selected prose.
        start = min(live_start, program_start)
        end = max(live_end + delta, program_start + len(program_text))
        live_text = program_text + live_text
        cursor_offset += len(program_text)
    start = max(0, min(start, len(inserted)))
    end = max(start, min(end, len(inserted)))
    return inserted[:start] + live_text + inserted[end:], start + cursor_offset


class AttachmentMentionEditor:
    """One composer session's view state; the panel still owns its raw draft."""

    def __init__(self):
        self.projection = PromptProjection("", "", ())
        self.raw_text = ""
        self.cursor_raw = 0
        self.selection = (0, 0)
        self.pending_cursor = None
        # A raw range to select with the next pending caret (the right-click menu's Select all).
        self.pending_selection: tuple[int, int] | None = None
        self.items = ()
        self.labels = {}
        self._items_by_identity = {}
        self._items_signature = None
        self._projection_cache = []
        self._geometry_cache = []
        self._badge_offsets = {}
        self._ordinals = {}
        self._kind_counts = {}
        self._label_cache = {}
        self._wrap_width = 0.0
        self._edited = False
        self._trigger = None
        self._dismissed_trigger = None
        self.picker_open = False
        self.picker_items = ()
        self.picker_index = 0
        self.picker_rect = None
        # @ 弹窗"资产库"块选中后的回调 (payload, @ 位置); None 时不显示资产库块
        self.on_library_pick = None
        self.picker_frame = mp.PickerFrame(split=0.6)
        self._asset_picker = None
        self._picker_identity = None
        self.input_rect = ((0.0, 0.0), (0.0, 0.0))
        self.pointer_raw = 0
        self.scroll_y = 0.0
        self.refocus = False
        self._input_active = False
        self._input_draw_list: imgui.DrawList | None = None
        # The input's own draw list this frame (None while it settles focus); overlays
        # on its text, such as a skill chip, draw there like the reference badges.
        self.text_draw_list: imgui.DrawList | None = None
        self._focus_requested = False
        self._focus_settle_frames = 0
        self._history = [("", 0)]
        self._history_index = 0
        self._pending_accept = None
        self._library_accept = False
        self._suppress_newline = False
        self.token_rects = ()
        self.badge_rects = ()
        self._token_draw_rects = ()
        # The text the native editor drew this frame. Chips are laid over
        # that text, so geometry from any other projection would overlap it.
        self._rendered_text: str | None = None
        self.hovered_attachment_id = ""
        self._scroll_sample_ok = False
        self._token_drag = None
        self._token_drag_raw = ""
        self._token_drag_started = False
        self._token_drag_external = False
        self._token_press_position = (0.0, 0.0)
        self._source_list_id = ""
        self._local_states: dict[str, tuple[str, float]] = {}

    def _remember_edit(self, text, cursor):
        if self._history[self._history_index][0] == text:
            return
        self._history[self._history_index + 1:] = []
        self._history.append((text, cursor))
        if len(self._history) > 128:
            self._history.pop(0)
        self._history_index = len(self._history) - 1

    def _undo(self, redo=False):
        index = self._history_index + (1 if redo else -1)
        if 0 <= index < len(self._history):
            self._history_index = index
            self.raw_text, self.cursor_raw = self._history[index]
            self.pending_cursor = self.cursor_raw
            self.refocus = True
            self.picker_open = False
            self._trigger = None

    @profile("genesis.reference_mapping")
    def set_items(self, items):
        items = tuple(attachment_input(value) for value in items)
        # Status animation and semantic candidates do not affect text geometry.
        # Labels/aliases, replacement objects and language changes do.
        language = tuple(_T(value) for value in (*_KIND_LABELS.values(), "Local", "Surface", "Material"))
        signature = (tuple((id(item), item.id, item.reference_aliases,
                            item.local_reference.get("kind"), item.local_reference.get("label"))
                           for item in items), language)
        if signature == self._items_signature:
            return
        self._items_signature = signature
        self.items = items
        labels, identities = {}, {}
        for item in self.items:
            kind = item.local_reference.get("kind") or item.media_kind
            if kind in {"point", "region"}:
                kind = "local"
            if item.id not in self._ordinals:
                self._kind_counts[kind] = self._kind_counts.get(kind, 0) + 1
                self._ordinals[item.id] = self._kind_counts[kind]
            label = attachment_reference_label(item, self._ordinals[item.id], translate=_T)
            for identity in (item.id, *item.reference_aliases):
                labels[identity] = label
                identities[identity] = item
                self._label_cache[identity] = label
        self.labels, self._items_by_identity = labels, identities

    def _font_signature(self):
        return (imgui.get_font(), imgui.get_font_size(), imgui.get_text_line_height())

    @profile("genesis.projection")
    def project(self, text):
        font = self._font_signature() if self._wrap_width > 0 else None
        signature = (text, tuple(self.labels.items()), tuple(self._label_cache.items()),
                     self._wrap_width, font, _T("@Attachment"), _T("Missing attachment"))
        for key, result in self._projection_cache:
            if signature == key:
                return result
        pieces, tokens = [], []
        raw_cursor = display_cursor = 0
        leading, trailing = attachment_badge_padding(self._wrap_width) if self._wrap_width > 0 else ("", "")
        for match in _REFERENCE.finditer(text):
            plain = text[raw_cursor:match.start()]
            pieces.append(plain)
            display_cursor += len(plain)
            item_id = match.group(1)
            valid = item_id in self.labels
            label = self.labels.get(item_id) or self._label_cache.get(item_id) or _T("@Attachment")
            if not valid:
                label += " [" + _T("Missing attachment") + "]"
            display_label = attachment_badge_label(label, self._wrap_width, leading, trailing) if self._wrap_width > 0 else label
            piece = leading + display_label + trailing
            pieces.append(piece)
            tokens.append(PromptInlineToken(
                kind="attachment" if valid else "missing_attachment",
                raw_start=match.start(), raw_end=match.end(),
                display_start=display_cursor, display_end=display_cursor + len(piece),
                label_start=display_cursor + len(leading), label_end=display_cursor + len(leading) + len(display_label),
                label=label, raw_text=match.group(0), binding_id=item_id,
            ))
            display_cursor += len(piece)
            raw_cursor = match.end()
        pieces.append(text[raw_cursor:])
        result = PromptProjection(text, "".join(pieces), tuple(tokens))
        if self._wrap_width > 0:
            result = wrap_atomic_projection(result, self._wrap_width, lambda s: imgui.calc_text_size(s)[0])
        self._projection_cache.append((signature, result))
        del self._projection_cache[:-4]
        return result

    @profile("genesis.reference_geometry")
    def visual_geometry(self):
        """Cache wrapping and relative badge positions independently of scrolling."""
        signature = (self.projection, self._wrap_width, self._font_signature())
        for key, lines, badges, offsets in self._geometry_cache:
            if signature == key:
                self._badge_offsets = offsets
                return lines, badges
        text = self.projection.display_text
        lines = self.projection.display_lines()
        badges, offsets = [], {}
        for token in self.projection.tokens:
            start_badge, end_badge = attachment_badge_span(self.projection, token)
            offsets[token.raw_start] = imgui.calc_text_size(text[start_badge:token.label_start])[0]
            for row, (start, end) in enumerate(lines):
                lo, hi = max(start, start_badge), min(end, end_badge)
                if lo < hi:
                    badges.append((token, row, imgui.calc_text_size(text[start:lo])[0],
                                   imgui.calc_text_size(text[start:hi])[0]))
        result = tuple(badges)
        self._geometry_cache.append((signature, lines, result, offsets))
        del self._geometry_cache[:-4]
        self._badge_offsets = offsets
        return lines, result

    def insert(self, raw_text, items, cursor=None, replace_end=None):
        """Insert stable raw references without mutating any attachment files."""
        start = self.cursor_raw if cursor is None else cursor
        start = max(0, min(start, len(raw_text)))
        end = start if replace_end is None else max(start, min(replace_end, len(raw_text)))
        for match in _REFERENCE.finditer(raw_text):
            if match.start() < start < match.end():
                start = match.end()
                end = max(start, end)
        refs = "".join(attachment_reference_token(item) for item in items)
        if not refs:
            return raw_text
        prefix, suffix = raw_text[:start], raw_text[end:]
        self._remember_edit(raw_text, start)
        self.raw_text = prefix + refs + suffix
        self.pending_cursor = self.cursor_raw = len(prefix) + len(refs)
        self._remember_edit(self.raw_text, self.cursor_raw)
        self.refocus = True
        self.picker_open = False
        self._trigger = None
        return self.raw_text

    def choose(self, item):
        if self._trigger is None:
            return self.raw_text
        return self.insert(self.raw_text, (item,), self._trigger, self.cursor_raw)

    def _update_picker(self, active):
        if not active:
            return
        cursor = max(0, min(self.cursor_raw, len(self.raw_text)))
        prefix = self.raw_text[:cursor]
        trigger = prefix.rfind("@")
        if trigger < 0 or (self._asset_picker is None and any(ch.isspace() for ch in prefix[trigger + 1:])):
            self.picker_open = False
            self._trigger = self._dismissed_trigger = None
            return
        # Email addresses and text within raw references are ordinary text.
        if (trigger and (prefix[trigger - 1].isascii() and prefix[trigger - 1].isalnum())) or any(
            m.start() <= trigger < m.end() for m in _REFERENCE.finditer(self.raw_text)
        ):
            self.picker_open = False
            return
        if self._dismissed_trigger == trigger:
            return
        query = prefix[trigger + 1:].casefold()
        items = tuple(item for item in self.items if query in (
            self.labels[item.id] + " " + str(item.name or ("" if isinstance(item, CapturePlaceholder) else Path(item.path).name)) + " " + attachment_source_label(item)
        ).casefold())
        if trigger != self._trigger:
            if self._asset_picker is not None:
                self._asset_picker.close()
            self._asset_picker = None
            self._picker_identity = None
            self.picker_frame.size = None
        if trigger != self._trigger or items != self.picker_items:
            self.picker_index = 0
        self._trigger = trigger
        self.picker_items = items
        self.picker_open = True

    def _replace_buffer(self, data, projection, cursor_raw, selection_raw=None):
        text = projection.display_text
        if data.buf != text:
            data.delete_chars(0, data.buf_text_len)
            data.insert_chars(0, text)
        data.cursor_pos = _byte_index(text, projection.raw_to_display(cursor_raw, "right"))
        if selection_raw is None or selection_raw[0] == selection_raw[1]:
            data.selection_start = data.selection_end = data.cursor_pos
        else:
            data.selection_start = _byte_index(text, projection.raw_to_display(selection_raw[0], "left"))
            data.selection_end = _byte_index(text, projection.raw_to_display(selection_raw[1], "right"))

    def _callback(self, submitted, previous):
        def callback(data):
            self._input_draw_list = imgui.get_window_draw_list()
            if data.event_flag & imgui.InputTextFlags.CALLBACK_CHAR_FILTER:
                return int(self._suppress_newline and data.event_char in (10, 13))
            if data.event_flag & imgui.InputTextFlags.CALLBACK_EDIT:
                deferred_edit = self.pending_cursor is not None and previous.raw_text != submitted.raw_text
                base = previous if previous.raw_text == submitted.raw_text or deferred_edit else submitted
                edit_range = self.selection
                delete_direction = 0
                if edit_range[0] == edit_range[1]:
                    cursor = edit_range[0]
                    if imgui.is_key_pressed(imgui.Key.KEY_BACKSPACE, repeat=True):
                        edit_range = (max(0, cursor - 1), cursor)
                        delete_direction = -1
                    elif imgui.is_key_pressed(imgui.Key.KEY_DELETE, repeat=True):
                        edit_range = (cursor, min(len(base.display_text), cursor + 1))
                        delete_direction = 1
                result = reconcile_display_edit(base, data.buf, edit_range, delete_direction=delete_direction)
                if deferred_edit:
                    self.raw_text, self.cursor_raw = _merge_deferred_edit(
                        previous.raw_text, submitted.raw_text, result.raw_text, result.cursor_raw,
                    )
                else:
                    self.raw_text = result.raw_text
                    self.cursor_raw = result.cursor_raw
                self._remember_edit(self.raw_text, self.cursor_raw)
                self.projection = self.project(self.raw_text)
                self._replace_buffer(data, self.projection, self.cursor_raw)
                self.pending_cursor = None
                self._edited = True
            else:
                if data.buf != submitted.display_text:
                    old = previous if data.buf == previous.display_text else submitted
                    cursor = old.display_to_raw(_char_index(data.buf, data.cursor_pos))
                    selection = (
                        old.display_to_raw(_char_index(data.buf, data.selection_start), "left"),
                        old.display_to_raw(_char_index(data.buf, data.selection_end), "right"),
                    )
                    self._replace_buffer(data, submitted, self.pending_cursor if self.pending_cursor is not None else cursor,
                                         None if self.pending_cursor is not None else selection)
                if self.pending_cursor is not None:
                    self._replace_buffer(data, submitted, self.pending_cursor, self.pending_selection)
                    self.pending_cursor = None
                    self.pending_selection = None
                self.projection = submitted
                char = _char_index(data.buf, data.cursor_pos)
                left = imgui.is_key_pressed(imgui.Key.KEY_LEFT_ARROW, repeat=True)
                right = imgui.is_key_pressed(imgui.Key.KEY_RIGHT_ARROW, repeat=True)
                if left or right:
                    char = submitted.skip_visual_break(char, self.cursor_raw, -1 if left else 1)
                    position = _byte_index(data.buf, char)
                    if data.selection_start == data.cursor_pos:
                        data.selection_start = position
                    if data.selection_end == data.cursor_pos:
                        data.selection_end = position
                    data.cursor_pos = position
                if data.selection_start == data.selection_end:
                    char = _char_index(data.buf, data.cursor_pos)
                    token = submitted.token_containing_display_position(char)
                    if token is not None:
                        if imgui.is_key_pressed(imgui.Key.KEY_LEFT_ARROW, repeat=True):
                            char = token.display_start
                        elif imgui.is_key_pressed(imgui.Key.KEY_RIGHT_ARROW, repeat=True):
                            char = token.display_end
                        else:
                            char = min((token.display_start, token.display_end), key=lambda p: abs(p - char))
                        data.cursor_pos = _byte_index(data.buf, char)
                        data.selection_start = data.selection_end = data.cursor_pos
            self.selection = (_char_index(data.buf, data.selection_start), _char_index(data.buf, data.selection_end))
            self.cursor_raw = self.projection.display_to_raw(_char_index(data.buf, data.cursor_pos))
            self._rendered_text = data.buf
            return 0
        return callback

    @profile("genesis.input")
    def draw_input(self, label, raw_text, items, size, flags, *, ime_active=False, app=None, source_list_id="",
                   hold_enter=False):
        """The composer's editor with inline references.

        ``hold_enter``: another menu over the composer (the skill menu) takes this frame's
        Enter; the editor stays active and inserts no line, while typed or committed text
        still goes in.
        """
        self.set_items(items)
        self.raw_text = raw_text
        self._remember_edit(raw_text, self.cursor_raw)
        self._source_list_id = source_list_id
        if app is not None and not (flags & imgui.InputTextFlags.READ_ONLY):
            if self._prepare_token_gesture(app, raw_text):
                flags |= imgui.InputTextFlags.READ_ONLY
        consumed = False
        pending_accept, self._pending_accept = self._pending_accept, None
        deferred_enter = False
        io = imgui.get_io()
        if io.key_shift and not io.key_ctrl:
            # Let the native editor insert Shift+Enter at the current selection.
            # Ctrl+Shift+Enter keeps the existing Ctrl+Enter behavior.
            flags &= ~imgui.InputTextFlags.CTRL_ENTER_FOR_NEW_LINE
        editing = self._input_active or imgui.get_active_id() == imgui.get_id(label)
        if not ime_active and editing and (io.key_ctrl or io.key_super):
            if imgui.is_key_pressed(imgui.Key.KEY_Z, repeat=False):
                self._undo(redo=bool(io.key_shift))
                consumed = True
            elif imgui.is_key_pressed(imgui.Key.KEY_Y, repeat=False):
                self._undo(redo=True)
                consumed = True
        if self.picker_open and not ime_active and not consumed:
            if imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
                if self._asset_picker is None:
                    self.picker_open = False
                    self._dismissed_trigger = self._trigger
                consumed = True
                self.refocus = self._asset_picker is None
            elif not io.key_ctrl and not io.key_shift and imgui.is_key_pressed(imgui.Key.KEY_ENTER, repeat=False):
                self._pending_accept = (self.raw_text, self._trigger)
                deferred_enter = True
                consumed = True
            elif self._asset_picker is None and imgui.is_key_pressed(imgui.Key.KEY_DOWN_ARROW, repeat=True):
                self.picker_index = (self.picker_index + 1) % max(1, len(self.picker_items))
                consumed = True
            elif self._asset_picker is None and imgui.is_key_pressed(imgui.Key.KEY_UP_ARROW, repeat=True):
                self.picker_index = (self.picker_index - 1) % max(1, len(self.picker_items))
                consumed = True
        if consumed and self.raw_text == raw_text and not deferred_enter:
            flags |= imgui.InputTextFlags.READ_ONLY
        self._suppress_newline = deferred_enter or pending_accept is not None or hold_enter
        if self._suppress_newline:
            # Keep the native editor active while an IME's final characters
            # follow its Enter event. Char-filter eats only the newline.
            flags &= ~imgui.InputTextFlags.CTRL_ENTER_FOR_NEW_LINE
        self._focus_requested = self.refocus
        if self.refocus:
            self._focus_settle_frames = 2
            if app is not None:
                app.request_keyboard_focus()
            imgui.set_keyboard_focus_here()
            self.refocus = False
        previous = self.projection
        # Explicit rows must fit inside both paddings and the scrollbar gutter.
        self._wrap_width = max(1.0, (imgui.get_content_region_avail()[0] if size[0] < 0 else size[0])
                               - 2 * imgui.get_style().frame_padding[0] - imgui.get_style().scrollbar_size)
        submitted = self.project(self.raw_text)
        preedit_text = (app.ime_preedit_text(imgui.get_id(label))
                        if app is not None and hasattr(app, "ime_preedit_text") else "")
        if preedit_text:
            submitted = with_ime_preedit(submitted, self.cursor_raw, preedit_text)
            submitted = wrap_atomic_projection(submitted, self._wrap_width, lambda s: imgui.calc_text_size(s)[0])
        copy_projection, copy_selection = previous, self.selection
        self._edited = False
        flags &= ~imgui.InputTextFlags.WORD_WRAP
        flags |= imgui.InputTextFlags.NO_HORIZONTAL_SCROLL
        flags |= imgui.InputTextFlags.NO_UNDO_REDO
        self._input_draw_list = None
        # Inactive and read-only editors draw the submitted text; an active
        # editable one reports its final buffer from the callback.
        self._rendered_text = submitted.display_text
        read_only = bool(flags & imgui.InputTextFlags.READ_ONLY)
        if read_only:
            # SlimGUI's read-only callback exposes a borrowed display buffer.
            # Never rewrite it; synchronize the editable buffer on the next frame.
            changed, display = imgui.input_text_multiline(label, submitted.display_text, size, flags)
        else:
            flags |= (imgui.InputTextFlags.CALLBACK_EDIT | imgui.InputTextFlags.CALLBACK_ALWAYS
                      | imgui.InputTextFlags.CALLBACK_CHAR_FILTER)
            changed, display = imgui.input_text_multiline(label, submitted.display_text, size, flags,
                                                          self._callback(submitted, previous))
        if not self._edited:
            self.projection = submitted
            if changed and not read_only and display != submitted.display_text:
                result = reconcile_display_edit(submitted, display)
                self.raw_text, self.cursor_raw = result.raw_text, result.cursor_raw
                self._remember_edit(self.raw_text, self.cursor_raw)
                self.projection = self.project(self.raw_text)
        self.input_rect = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        if imgui.is_item_active():
            copy_raw_selection(copy_projection, copy_selection)
        if app is not None and imgui.is_item_active() and hasattr(app, "note_ime_caret"):
            app.note_ime_caret(imgui.get_id(label), self.cursor_raw, preedit_text)
        if preedit_text and app is not None and hasattr(app, "publish_ime_preedit_rects"):
            app.publish_ime_preedit_rects(self._preedit_rects(submitted))
        self._input_active = imgui.is_item_active() or imgui.is_item_focused()
        if app is not None and imgui.is_item_active():
            app.publish_text_keyboard()
        if not consumed:
            self._update_picker(self._input_active)
        if pending_accept is not None:
            consumed = True
            if not ime_active and not self._edited and pending_accept == (self.raw_text, self._trigger):
                if self.picker_open:
                    if self._asset_picker is not None:
                        self._library_accept = True
                    elif self.picker_items:
                        self.choose(self.picker_items[self.picker_index])
        # A native text/IME commit and Enter delivered together edits only.
        consumed = consumed or (self._edited and imgui.is_key_pressed(imgui.Key.KEY_ENTER, repeat=False))
        consumed = consumed or (ime_active and imgui.is_key_pressed(imgui.Key.KEY_ENTER, repeat=False))
        if consumed:
            self.pending_cursor = self.cursor_raw
            self.refocus = True
        return self.raw_text, consumed

    @profile("genesis.input_finish")
    def finish_input(self, label: str, pointer_position: tuple[float, float] | None = None,
                     *, app: AIStudio | None = None) -> str | None:
        """Sample the native wrapped editor scroll after its LastItem consumers."""
        pmin, pmax = self.input_rect
        size = (max(1.0, pmax[0] - pmin[0]), max(1.0, pmax[1] - pmin[1]))
        draw_list = self._input_draw_list
        if not self._focus_settle_frames:
            visible = imgui.begin_child(label, size)
            draw_list = imgui.get_window_draw_list()
            self._scroll_sample_ok = bool(visible)
            if visible:
                self.scroll_y = imgui.get_scroll_y()
            imgui.end_child()
        else:
            self._focus_settle_frames -= 1
            self._scroll_sample_ok = False
        self.text_draw_list = draw_list
        pad = imgui.get_style().frame_padding
        pointer = imgui.get_io().mouse_pos if pointer_position is None else pointer_position
        if (self._token_drag is not None or pointer_position is not None
                or (pmin[0] <= pointer[0] < pmax[0] and pmin[1] <= pointer[1] < pmax[1])):
            self.pointer_raw = self.raw_index_at_pointer(
                pointer, (pmin[0] + pad[0], pmin[1] + pad[1] - self.scroll_y))
        self.token_rects = self._token_rectangles()
        if app is not None:
            if draw_list is not None:
                self._draw_inline_references(app, draw_list=draw_list)
            else:
                # The first keyboard-focus request settles next frame. Do
                # not re-enter its child (which steals that focus), or draw
                # a second label under the native text in the parent list.
                self.badge_rects = ()
            if self._token_drag is not None and imgui.is_mouse_released(imgui.MouseButton.LEFT):
                moved = None
                if (self._token_drag_started and self._scroll_sample_ok
                    and self._pointer_in_input() and self._window_owns_pointer()):
                    moved = self.move_dragged_reference(self.raw_text, self.pointer_raw)
                    # Returning from another panel still belongs to this exact
                    # text occurrence. Do not also deliver it as an attachment.
                    if self._token_drag_external:
                        get_asset_drag(app).cancel()
                if moved is not None or not self._token_drag_external:
                    self._clear_token_gesture()
                return moved
        return None

    def _item_for_identity(self, identity):
        return self._items_by_identity.get(identity)

    def _window_owns_pointer(self):
        flags = imgui.HoveredFlags.CHILD_WINDOWS | imgui.HoveredFlags.NO_POPUP_HIERARCHY
        if self._token_drag_external:
            flags |= imgui.HoveredFlags.ALLOW_WHEN_BLOCKED_BY_ACTIVE_ITEM
        return imgui.is_window_hovered(flags)

    def _pointer_in_input(self):
        pmin, pmax = self.input_rect
        x, y = imgui.get_mouse_pos()
        return pmin[0] <= x < pmax[0] - imgui.get_style().scrollbar_size and pmin[1] <= y < pmax[1]

    def _clear_token_gesture(self):
        self._token_drag = None
        self._token_drag_started = False
        self._token_drag_external = False

    def _trigger_screen_anchor(self):
        """@ 触发符在屏幕上的位置 (x, 行顶, 行底); 找不到时退回输入框左上角。"""
        pmin, _pmax = self.input_rect
        line_height = imgui.get_text_line_height()
        if self._trigger is None:
            return pmin[0], pmin[1], pmin[1] + line_height
        text = self.projection.display_text
        display = self.projection.raw_to_display(self._trigger, "left")
        lines, _badges = self.visual_geometry()
        pad = imgui.get_style().frame_padding
        origin = (pmin[0] + pad[0], pmin[1] + pad[1] - self.scroll_y)
        for row, (start, end) in enumerate(lines):
            if start <= display <= end:
                x = origin[0] + imgui.calc_text_size(text[start:display])[0]
                top = origin[1] + row * line_height
                return x, top, top + line_height
        return pmin[0], pmin[1], pmin[1] + line_height

    def _preedit_rects(self, projection):
        """组字串在屏幕上的矩形 (按本帧折行几何, 跨行时每行一段)。"""
        preedit = projection.preedit
        if preedit is None:
            return ()
        text = projection.display_text
        lines = projection.display_lines()
        pad = imgui.get_style().frame_padding
        pmin = self.input_rect[0]
        origin = (pmin[0] + pad[0], pmin[1] + pad[1] - self.scroll_y)
        line_height = imgui.get_text_line_height()
        rects = []
        for row, (start, end) in enumerate(lines):
            lo, hi = max(start, preedit.display_start), min(end, preedit.display_end)
            if lo >= hi:
                continue
            x0 = origin[0] + imgui.calc_text_size(text[start:lo])[0]
            x1 = origin[0] + imgui.calc_text_size(text[start:hi])[0]
            top = origin[1] + row * line_height
            rects.append(((x0, top), (x1, top + line_height)))
        return tuple(rects)

    def _token_rectangles(self):
        """Use the native editor's current font, wrapping, and sampled scroll."""
        text = self.projection.display_text
        self._token_draw_rects = ()
        if not self.projection.tokens:
            return ()
        if self._rendered_text is not None and self._rendered_text != text:
            # The native rows came from another buffer; skip the chips for
            # this frame instead of drawing them over unrelated text.
            return ()
        _lines, geometry = self.visual_geometry()
        pad = imgui.get_style().frame_padding
        pmin, pmax = self.input_rect
        origin = (pmin[0] + pad[0], pmin[1] + pad[1] - self.scroll_y)
        line_height = imgui.get_text_line_height()
        right = pmax[0] - imgui.get_style().scrollbar_size
        result, draw_rects = [], []
        for token, row, left_offset, right_offset in geometry:
            left = origin[0] + left_offset
            top = origin[1] + row * line_height
            ra = (max(left, pmin[0]), max(top, pmin[1]))
            end_x = origin[0] + right_offset
            rb = (min(end_x, right), min(top + line_height, pmax[1]))
            if ra[0] < rb[0] and ra[1] < rb[1]:
                result.append((token, ra, rb))
                draw_rects.append((token, (left, top), (end_x, top + line_height)))
        self._token_draw_rects = tuple(draw_rects)
        return tuple(result)

    def _prepare_token_gesture(self, app, raw_text):
        controller = get_asset_drag(app)
        down = imgui.is_mouse_down(imgui.MouseButton.LEFT)
        released = imgui.is_mouse_released(imgui.MouseButton.LEFT)
        if self._token_drag is not None:
            if (self._token_drag_raw != raw_text or controller.blocked
                or (self._token_drag_external and controller.payload is None)
                or imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False)
                or imgui.is_mouse_clicked(imgui.MouseButton.RIGHT)
                or (not down and not released)):
                if self._token_drag_external and self._token_drag_raw != raw_text:
                    controller.cancel()
                self._clear_token_gesture()
        if (self._token_drag is None and controller.payload is None and not controller.blocked
            and self._scroll_sample_ok and raw_text == self.projection.raw_text and self._window_owns_pointer()
            and not imgui.get_io().mouse_wheel and imgui.is_mouse_clicked(imgui.MouseButton.LEFT)):
            # Reject geometry from a different composer position (e.g. a newly inserted card row).
            position = imgui.get_cursor_screen_pos()
            if abs(position[0] - self.input_rect[0][0]) < 1 and abs(position[1] - self.input_rect[0][1]) < 1:
                for token, ra, rb in self.token_rects:
                    if token.kind == "attachment" and imgui.is_mouse_hovering_rect(ra, rb, clip=False):
                        self._token_drag = (token.raw_start, token.raw_end, token.binding_id)
                        self._token_drag_raw = raw_text
                        self._token_press_position = tuple(imgui.get_mouse_pos())
                        imgui.clear_active_id()
                        imgui.consume_io_mouse_clicked(imgui.MouseButton.LEFT)
                        break
        if self._token_drag is None:
            return False
        if down or released:
            position = imgui.get_mouse_pos()
            moved = sum((position[i] - self._token_press_position[i]) ** 2 for i in (0, 1)) >= 9
            if moved:
                self._token_drag_started = True
                self.picker_open = False
        if down:
            imgui.clear_active_id()
            # A text move owns its release directly, just like prompt tokens.
            # Only leaving the editor promotes it to a cross-panel asset drag.
            if self._token_drag_started and not self._token_drag_external and not self._pointer_in_input():
                item = self._item_for_identity(self._token_drag[2])
                payload = pending_attachment_payload(item, self._source_list_id) if item is not None else None
                if payload is not None:
                    visual = item.preview_path or (item.path if item.media_kind == "image" else "")
                    if controller.begin(payload, TexturePool.get_tex_id(visual) if visual else 0) is not False:
                        self._token_drag_external = True
        if self._token_drag_external and controller.payload is not None:
            flags = imgui.DragDropFlags.SOURCE_EXTERN | imgui.DragDropFlags.SOURCE_NO_PREVIEW_TOOLTIP
            if imgui.begin_drag_drop_source(flags):
                imgui.set_drag_drop_payload(ASSET_DRAG_PAYLOAD_TYPE, controller.payload.to_bytes(), imgui.Cond.ALWAYS)
                imgui.end_drag_drop_source()
        elif released and not self._token_drag_started:
            item = self._item_for_identity(self._token_drag[2])
            if item is not None and item.local_reference and not isinstance(item, CapturePlaceholder):
                anchor = next(((lo, hi) for token, lo, hi in self.token_rects
                               if (token.raw_start, token.raw_end) == self._token_drag[:2]
                               and imgui.is_mouse_hovering_rect(lo, hi, clip=False)), None)
                app.local_references.open_reference(item, app.agent_panel._session_id, anchor=anchor)
            self.pending_cursor = self.cursor_raw = self._token_drag[1]
            self.refocus = not (item is not None and item.local_reference)
            self._clear_token_gesture()
        return down or self._token_drag_started

    def move_dragged_reference(self, raw_text: str, cursor: int) -> str | None:
        """Internal moves preserve the exact occurrence; external drops keep the draft intact."""
        if self._token_drag is None or not self._token_drag_started or raw_text != self._token_drag_raw:
            return None
        start, end, identity = self._token_drag
        if raw_text[start:end] != attachment_reference_token(identity):
            return None
        copy = bool(imgui.get_io().key_ctrl or imgui.get_io().key_shift)
        self._remember_edit(raw_text, self.cursor_raw)
        cursor = max(0, min(cursor, len(raw_text)))
        if start <= cursor <= end:
            result = raw_text
            cursor = end
        else:
            rest = raw_text if copy else raw_text[:start] + raw_text[end:]
            if not copy and cursor > end:
                cursor -= end - start
            result = rest[:cursor] + raw_text[start:end] + rest[cursor:]
            cursor += end - start
        self.raw_text = result
        self.pending_cursor = self.cursor_raw = cursor
        self._remember_edit(result, self.cursor_raw)
        self.refocus = True
        return result

    @profile("genesis.tags")
    def _draw_inline_references(self, app: AIStudio, *, draw_list: imgui.DrawList | None = None) -> None:
        self.hovered_attachment_id = ""
        self.badge_rects = ()
        if not self.token_rects:
            return
        controller = get_asset_drag(app)
        dragging = self._token_drag is not None and self._token_drag_started
        hover_allowed = self._window_owns_pointer() and controller.payload is None and not dragging
        # Multiline text is drawn in a child window, after its parent's draw
        # list. Its opaque badges must follow that text in the same list.
        dl = draw_list if draw_list is not None else imgui.get_window_draw_list()
        hovered = None
        hovered_rect = None
        badge_rects = []
        visuals = chat_visuals()
        reduced_motion = bool(getattr(getattr(app, "activity_island", None), "_reduced", False))
        phase = 0.0 if reduced_motion else (imgui.get_time() * .85) % 1.0
        dl.push_clip_rect(*self.input_rect, True)
        try:
            for index, (token, ra, rb) in enumerate(self.token_rects):
                item = self._item_for_identity(token.binding_id)
                is_source = dragging and self._token_drag[:2] == (token.raw_start, token.raw_end)
                is_hovered = hover_allowed and imgui.is_mouse_hovering_rect(ra, rb, clip=False)
                if is_hovered:
                    hovered = item
                    hovered_rect = (ra, rb)
                    self.hovered_attachment_id = token.binding_id
                    imgui.set_mouse_cursor(imgui.MouseCursor.HAND)
                _token, draw_min, draw_max = self._token_draw_rects[index]
                text_offset = self._badge_offsets[token.raw_start]
                slot_rect, text_rect = draw_attachment_badge(
                    dl, draw_min, draw_max, self.projection.display_text[token.label_start:token.label_end],
                    item.media_kind if item is not None else "file", text_offset=text_offset,
                    hovered=is_hovered, active=is_source)
                badge_rects.append((token, slot_rect, text_rect))
                if item is not None and item.local_reference:
                    state = app.local_references.recognition_status(item, app.agent_panel._session_id)
                    now = imgui.get_time()
                    previous_state, changed_at = self._local_states.get(item.id, (state, now))
                    if previous_state != state:
                        changed_at = now
                    self._local_states[item.id] = state, changed_at
                    if state in {"preparing", "queued"}:
                        center = (draw_max[0] - 5., draw_min[1] + 5.)
                        dl.add_circle(center, 3., imgui.color_convert_float4_to_u32(visuals["accent"]), thickness=1.5)
                    elif state in {"running", "recognizing"}:
                        center = (draw_max[0] - 5., draw_min[1] + 5.)
                        angle = phase * pi * 2.
                        points = [(center[0] + cos(angle + part * pi / 7.) * 4.,
                                   center[1] + sin(angle + part * pi / 7.) * 4.) for part in range(6)]
                        color = imgui.color_convert_float4_to_u32(visuals["accent"])
                        for a, b in zip(points, points[1:]):
                            dl.add_line(a, b, color, 1.5)
                    elif state == "failed":
                        dl.add_circle_filled((draw_max[0] - 4, draw_max[1] - 4), 2.,
                                             imgui.color_convert_float4_to_u32(visuals["danger"]))
                    elif not reduced_motion and state in {"succeeded", "idle"} and 0 <= now - changed_at < .6:
                        progress = (now - changed_at) / .6
                        color = (*visuals["accent"][:3], (1. - progress) * .7)
                        dl.add_circle((draw_max[0] - 5., draw_min[1] + 5.), 4. + progress * 5.,
                                      imgui.color_convert_float4_to_u32(color), thickness=1.5)
            if dragging and self._pointer_in_input() and self._window_owns_pointer():
                display = self.projection.raw_to_display(self.pointer_raw)
                lines, _badges = self.visual_geometry()
                row = next((i for i, (start, end) in enumerate(lines) if start <= display <= end), len(lines) - 1)
                start = lines[row][0]
                pad = imgui.get_style().frame_padding
                x = self.input_rect[0][0] + pad[0] + imgui.calc_text_size(self.projection.display_text[start:display])[0]
                y = self.input_rect[0][1] + pad[1] - self.scroll_y + row * imgui.get_text_line_height()
                dl.add_line((x, y), (x, y + imgui.get_text_line_height()),
                            imgui.color_convert_float4_to_u32(chat_visuals()["accent"]), 2.0)
        finally:
            dl.pop_clip_rect()
        self.badge_rects = tuple(badge_rects)
        if hovered is not None:
            self._draw_attachment_hover(app, hovered, anchor=HoverRect(*hovered_rect) if hovered_rect else None)
            if isinstance(hovered, CapturePlaceholder) and imgui.is_mouse_clicked(imgui.MouseButton.RIGHT):
                self._capture_menu_id = hovered.id
                imgui.open_popup("##LocalCaptureActions")
        elif self.hovered_attachment_id:
            request_item_tooltip(_T("Remove or replace missing attachment references before sending"))
        if imgui.begin_popup("##LocalCaptureActions"):
            identity = self.__dict__.get("_capture_menu_id", "")
            captured = self._item_for_identity(identity)
            if isinstance(captured, CapturePlaceholder) and captured.state == "failed":
                if imgui.menu_item(_T("Retry preparation"))[0]:
                    app.local_references.retry_capture(identity, app.agent_panel._session_id)
                if imgui.menu_item(_T("Locate and sample again"))[0]:
                    app.local_references.reposition_capture(identity, app.agent_panel._session_id)
            if imgui.menu_item(_T("Remove reference"))[0]:
                app.agent_panel.remove_capture(identity, app.agent_panel._session_id)
            imgui.end_popup()

    def _draw_attachment_hover(self, app, item, anchor=None):
        if isinstance(item, CapturePlaceholder):
            request_item_tooltip(_T(item.reason or "Preparing local reference") + "\n" + _T("Right-click for reference actions"))
            return
        if item.local_reference:
            app.local_references.hover(item.local_reference)
            if app.local_references.visible:
                return
            if app.local_references.recognition_status(item, app.agent_panel._session_id) == "failed":
                reason = app.local_references.recognition_reason(item, app.agent_panel._session_id)
                if reason:
                    request_item_tooltip(_T(reason))
                    return
            # The part card a marker on the object shows, with the same large image.
            record = app.asset_focus.snapshot_record(item.local_reference.get("focus_id", ""))
            crop = app.asset_focus_overlay.previews.crop(record) if record is not None else ""
            media = (focus_hover_media(record, crop, in_chat=True) if crop
                     else reference_hover_media(item.local_reference, title=self.labels[item.id]))
            if anchor is None:
                anchor = HoverRect(tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
            draw_part_hover(app, media, anchor=anchor)
            return
        # 统一的媒体悬停预览 (与图片/视频提示词、资产库同一样式, 保持原始宽高比)
        kind = item.media_kind if item.media_kind in {"image", "video"} else "file"
        draw_media_hover(app, anchor=anchor, media=HoverMedia(
            path=item.path, kind=kind,
            title=self.labels[item.id] + " · " + str(item.name or Path(item.path).name),
            details=attachment_source_label(item), preview_path=item.preview_path or "",
            key=f"attachment:{item.id}",
        ))

    def raw_index_at_pointer(self, position, origin):
        text = self.projection.display_text
        measure = lambda value: imgui.calc_text_size(value)[0]
        lines, _badges = self.visual_geometry()
        line = max(0, min(int((position[1] - origin[1]) / max(1, imgui.get_text_line_height())), len(lines) - 1))
        start, end = lines[line]
        x = max(0.0, position[0] - origin[0])
        lo, hi = start, end
        while lo < hi:
            middle = (lo + hi + 1) // 2
            if measure(text[start:middle]) <= x:
                lo = middle
            else:
                hi = middle - 1
        return self.projection.display_to_raw(lo)

    def draw_picker(self, app, on_choose, owner):
        """Show the full reference library while the composer keeps @search focus."""
        if not self.picker_open:
            if self._asset_picker is not None:
                self._asset_picker.close()
                self._asset_picker = None
            if not self.picker_frame.pinned:
                self.picker_frame.reset_transient()
            if not self.picker_frame.pinned:
                return

        def draw():
            if self.on_library_pick is not None and app.asset_library_ui is not None:
                # Lazy import resolves the attachment / reference UI / browser cycle.
                from ...component.asset_picker import AssetPicker

                if self._asset_picker is None:
                    self._asset_picker = AssetPicker(app)
                    self._asset_picker.browser.reference_destination = "Agent conversation"
                    self._asset_picker.bind_query(self.raw_text, self._trigger, self.cursor_raw)
                    # The destination is this @ in this draft; the attachment list may
                    # grow meanwhile (a capture finishing, a file dropped) without
                    # changing where the references go.
                    self._picker_identity = (self._trigger, id(self))
                picker = self._asset_picker
                if not picker.sync_query(self.raw_text):
                    self._close_picker(app)
                    return
                accept, self._library_accept = self._library_accept, False
                picked = picker.draw(accept=accept)
                rect = picker.window.rect
                self.picker_rect = ((rect[0], rect[1]), (rect[0] + rect[2], rect[1] + rect[3])) if rect else None
                if picked is not None:
                    identity = (self._trigger, id(self))
                    if identity != self._picker_identity:
                        app.push_error_message(_T("Reference destination changed; select assets again"))
                        self._close_picker(app)
                    else:
                        self._choose_library_asset(app, picked, on_choose)
                elif picker.cancelled:
                    self._close_picker(app)
                return

            frame = self.picker_frame
            if not self.picker_open and not frame.pinned:
                return
            pmin, pmax = self.input_rect
            io = imgui.get_io()
            library_available = self.on_library_pick is not None and getattr(app, "asset_library_ui", None) is not None
            bounds = (4.0, 4.0, io.display_size[0] - 4.0, io.display_size[1] - 4.0)
            if frame.size is None:
                frame.size = mp.default_picker_size() if library_available else (
                    mp.default_picker_size()[0],
                    min(mp.picker_height(len(self.picker_items), False) + imgui.get_text_line_height() + 8.0,
                        io.display_size[1] - 8))
            if frame.pos is None:
                frame.pos = mp.caret_popup_pos(self._trigger_screen_anchor(), frame.size, bounds, prefer_above=True)
            x = min(max(frame.pos[0], bounds[0]), max(bounds[0], bounds[2] - frame.size[0]))
            y = min(max(frame.pos[1], bounds[1]), max(bounds[1], bounds[3] - frame.size[1]))
            frame.pos = (x, y)
            width, height = frame.size
            imgui.set_next_window_pos(frame.pos, imgui.Cond.ALWAYS)
            imgui.set_next_window_size(frame.size, imgui.Cond.ALWAYS)
            pop_style = mp.push_picker_window_style()
            flags = (imgui.WindowFlags.NO_TITLE_BAR | imgui.WindowFlags.NO_RESIZE | imgui.WindowFlags.NO_MOVE
                     | imgui.WindowFlags.NO_SAVED_SETTINGS | imgui.WindowFlags.NO_FOCUS_ON_APPEARING
                     | imgui.WindowFlags.NO_NAV_FOCUS | imgui.WindowFlags.NO_SCROLLBAR
                     | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE)
            visible = imgui.begin("##AttachmentMentionPicker:" + owner, False, flags)[0]
            body = None
            try:
                manager = getattr(app, "overlay_manager", None)
                if manager is not None:
                    manager.register_current_window(level=OverlayLevel.PINNED if frame.pinned else OverlayLevel.PICKER)
                self.picker_rect = ((x, y), (x + width, y + height))
                if not visible:
                    return
                mp.draw_resize_handles(frame, "GenesisPicker")
                app.font_manager.push_content_font()
                body = mp.body_scope()
                if mp.draw_header(frame, _T("Insert assets"), "GenesisPicker"):
                    self._close_picker(app)
                rows = [self._reference_row(item) for item in self.picker_items]

                def hover(index):
                    self.picker_index = index
                    self._draw_attachment_hover(app, self.picker_items[index])

                def draw_references(block_height):
                    clicked = mp.draw_reference_block(rows, selected_index=self.picker_index,
                                                      empty_text=_T("No matching attachments"),
                                                      id_prefix="GenesisRef", on_hover=hover, height=block_height)
                    if clicked is not None:
                        item = self.picker_items[clicked]
                        on_choose(self.choose(item))

                draw_references(max(1.0, imgui.get_content_region_avail()[1]
                                    - imgui.get_text_line_height() - imgui.get_style().item_spacing[1]))
                # 按下那一帧输入框仍是 ActiveItem, 默认 is_window_hovered() 会因
                # "被激活项阻挡" 返回 False, 把弹窗内点击误判为外部点击并先关窗,
                # 导致 selectable 在松开时已不存在。直接用弹窗矩形判断。
                if (not frame.pinned and imgui.is_mouse_clicked(imgui.MouseButton.LEFT)
                        and not imgui.is_mouse_hovering_rect((x, y), (x + width, y + height), clip=False)):
                    mx, my = io.mouse_pos
                    if not (pmin[0] <= mx <= pmax[0] and pmin[1] <= my <= pmax[1]):
                        self._close_picker(app)
            finally:
                if body is not None:
                    body.pop()
                    app.font_manager.pop_font()
                imgui.end()
                pop_style()
        manager = getattr(app, "overlay_manager", None)
        if manager is not None:
            manager.defer_window("agent-attachment-mentions:" + owner, draw)
        else:
            draw()

    def _reference_row(self, item):
        if isinstance(item, CapturePlaceholder):
            return mp.ReferenceRow(label=self.labels[item.id], subtitle=attachment_source_label(item),
                                   kind_label=attachment_kind_label(item))
        visual = item.preview_path or (item.path if item.media_kind == "image" else "")
        return mp.ReferenceRow(label=self.labels[item.id] + " · " + str(item.name or Path(item.path).name),
                               subtitle=attachment_source_label(item), thumb_path=visual,
                               kind_label=attachment_kind_label(item))

    def _close_picker(self, app):
        self.pending_cursor = self.cursor_raw
        self.picker_open = False
        self._dismissed_trigger = self._trigger
        self.refocus = True
        if self._asset_picker is not None:
            self._asset_picker.close()
            self._asset_picker = None
        mp.end_library_session(app)

    def _choose_library_asset(self, app, payload, on_choose):
        """Keep @ and the draft intact until the attachment batch commits."""
        if payload is None:
            return
        trigger = self._trigger if self._trigger is not None else self.cursor_raw
        end = (self._asset_picker.query_end if self._asset_picker is not None
               else max(trigger, min(self.cursor_raw, len(self.raw_text))))
        if self.on_library_pick(payload, trigger, end):
            self._close_picker(app)
            self._trigger = None
