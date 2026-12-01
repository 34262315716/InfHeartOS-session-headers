"""One selection owner per conversation; text gestures never start asset drags."""
from __future__ import annotations

from slimgui import imgui

from ...gui.tooltip import request_item_tooltip

from ..text_selection import SelectionState
from ....i18n import _T
from ...gui.widgets import mouse_hovering_rect


class TextSelectionController:
    def __init__(self, copy=None):
        self.state = SelectionState()
        self._copy = copy
        self.last_copied = ""
        self._geometries = {}
        self._press_pos = (0.0, 0.0)
        self._last_click = -10.0
        self._clicks = 0
        self._popup = "##conversation_text_selection"
        self._frame = -1
        self._claimed = False
        self._open_popup = False
        self._sources = {}
        self._frozen_source = None
        self._action = None
        self.action_rects = {}
        # Set when the host copied on the key press itself, so the same press seen by ImGui does not copy twice.
        self.copied_by_host = False

    def clear(self):
        self.state.clear()
        self._geometries.clear()
        self._sources.clear()
        self._frozen_source = None

    def bind_source(self, key, capture, action):
        self._sources[key] = capture
        self._action = action

    def snapshot(self):
        capture = self._sources.get(self.state.key)
        return capture(self.state.document, self.state.bounds) if capture and self.state.selected_text else None

    def _dispatch(self, action, source=None):
        source = source or self.snapshot()
        if source is not None and self._action is not None:
            self._action(action, source)
            self._claimed = True

    def draw_actions(self, app, key, width):
        """Compact in-flow controls: the selection stays frozen through clicks."""
        if self.state.key != key or self.state.dragging or not self.state.selected_text:
            return
        from ...gui.scene_surfaces import scene_button
        source = self.snapshot()
        if source is None:
            return
        unit = max(.65, imgui.get_font_size() / 20.)
        gap = min(6 * unit, max(0, width / 20))
        side = min(32 * unit, max(1, (width - 3 * gap) / 4))
        for index, (action, label, icon) in enumerate((
                ("copy", "Copy selection", "context_menu/clipboard"),
                ("rewrite", "Rewrite selected text", "context_menu/edit"),
                ("translate", "Translate selected text", "prompt/light"),
                ("save_prompt", "Save as prompt card", "prompt/picker_pinned"))):
            if index:
                imgui.same_line(0, gap)
            if scene_button("##ConversationSelection:" + action, icon=icon, size=(side, side), unit=unit):
                self._claimed = True
                if action == "copy":
                    self.copy()
                else:
                    self._dispatch(action, source)
            self.action_rects[action] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
            if imgui.is_item_hovered():
                # ImGui buttons activate on release. Preserve the source on
                # press as well, or finish_frame clears it before release.
                if imgui.is_mouse_down(imgui.MouseButton.LEFT):
                    self._claimed = True
                request_item_tooltip(_T(label))

    @property
    def suppress_links(self):
        return self.state.moved or bool(self.state.selected_text)

    def begin_frame(self):
        frame = imgui.get_frame_count()
        if frame != self._frame:
            self._frame = frame
            self._geometries.clear()
            self._claimed = False
            self.action_rects.clear()

    def interact(self, key, document, origin, width, height, *, exclusions=(), enabled=True):
        self.begin_frame()
        self._geometries[key] = (document, tuple(origin), width, height)
        self.state.sync(key, document)
        mouse = tuple(imgui.get_mouse_pos())
        end = (origin[0] + width, origin[1] + height)
        hovered = enabled and mouse_hovering_rect(origin, end)
        excluded = any(lo[0] <= mouse[0] <= hi[0] and lo[1] <= mouse[1] <= hi[1] for lo, hi in exclusions)
        if hovered and not excluded:
            imgui.set_mouse_cursor(imgui.MouseCursor.TEXT_INPUT)
            if imgui.is_mouse_clicked(imgui.MouseButton.LEFT):
                now = imgui.get_time()
                nearby = sum((mouse[i] - self._press_pos[i]) ** 2 for i in (0, 1)) < 36.0
                self._clicks = (self._clicks % 3) + 1 if now - self._last_click < .35 and nearby else 1
                self._last_click, self._press_pos = now, mouse
                self.state.begin(key, document, document.hit(mouse[0] - origin[0], mouse[1] - origin[1]),
                                 clicks=self._clicks, extend=imgui.get_io().key_shift)
                self._claimed = True
            if imgui.is_mouse_clicked(imgui.MouseButton.RIGHT):
                # The menu opens on any selectable text: over a selection it copies
                # it; elsewhere Copy is off and Select all takes this text.
                hit = document.hit(mouse[0] - origin[0], mouse[1] - origin[1])
                lo, hi = self.state.bounds if self.state.key == key else (0, 0)
                if self.state.key != key or not lo <= hit <= hi or lo == hi:
                    self.state.begin(key, document, hit)
                    self.state.dragging = False
                self._frozen_source = self.snapshot()
                self._open_popup = True
                self._claimed = True
        if self.state.key == key and self.state.dragging:
            # The original text press owns the gesture even over an asset icon.
            if not enabled:
                self.state.dragging = False
            elif imgui.is_mouse_down(imgui.MouseButton.LEFT):
                dx, dy = mouse[0] - self._press_pos[0], mouse[1] - self._press_pos[1]
                if dx * dx + dy * dy > 4.0:
                    self.state.extend(document.hit(mouse[0] - origin[0], mouse[1] - origin[1]))
            else:
                self.state.dragging = False
        return hovered and not excluded

    def paint(self, key, document, origin):
        if self.state.key != key:
            return
        dl = imgui.get_window_draw_list()
        clip_lo, clip_hi = dl.get_clip_rect_min(), dl.get_clip_rect_max()
        color = imgui.color_convert_float4_to_u32((.34, .73, 1.0, .32))
        for lo, hi in document.rectangles(*self.state.bounds):
            low, high = (origin[0] + lo[0], origin[1] + lo[1]), (origin[0] + hi[0], origin[1] + hi[1])
            if high[1] >= clip_lo[1] and low[1] <= clip_hi[1]:
                dl.add_rect_filled(low, high, color)

    def copy_from_host(self):
        """The host claimed Ctrl/Cmd+C over the conversation: copy now, whether or not ImGui sees the key."""
        self.copy()
        self.copied_by_host = True

    def copy(self):
        value = self.state.selected_text
        if not value:
            return
        if self._copy is None:
            import bpy
            bpy.context.window_manager.clipboard = value
        else:
            self._copy(value)
        self.last_copied = value

    def finish_frame(self):
        state = self.state
        if self._open_popup:
            imgui.open_popup(self._popup)
            self._open_popup = False
        if imgui.is_mouse_clicked(imgui.MouseButton.LEFT) and not self._claimed and not imgui.is_popup_open(self._popup):
            state.clear()
        if not imgui.is_mouse_down(imgui.MouseButton.LEFT):
            state.dragging = False
        if state.key is None:
            return
        io = imgui.get_io()
        if not io.want_text_input:
            # Ctrl+C, or Cmd+C on macOS, when ImGui receives the key. After a
            # click outside a text field it does not: the host then copies when
            # it claims the key (panels/app._conversation_copy_owned).
            if (io.key_ctrl or io.key_super) and imgui.is_key_pressed(imgui.Key.KEY_C, repeat=False):
                if not self.copied_by_host:
                    self.copy()
            if imgui.is_window_focused() and imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
                state.clear()
        if not imgui.is_key_down(imgui.Key.KEY_C):
            self.copied_by_host = False
        if imgui.begin_popup(self._popup):
            shortcut = "⌘C" if imgui.get_io().config_mac_osx_behaviors else "Ctrl+C"
            if imgui.menu_item(_T("Copy"), shortcut, False, bool(state.selected_text))[0]:
                self.copy()
            if imgui.menu_item(_T("Select all"))[0]:
                state.anchor, state.focus = 0, len(state.document.text)
            if self._frozen_source is not None:
                imgui.separator()
                for action, label in (("rewrite", "Rewrite selected text"), ("translate", "Translate selected text"),
                                      ("save_prompt", "Save as prompt card")):
                    if imgui.menu_item(_T(label))[0]:
                        self._dispatch(action, self._frozen_source)
            imgui.end_popup()
        if state.dragging and imgui.is_window_hovered():
            dl = imgui.get_window_draw_list()
            low, high = dl.get_clip_rect_min()[1], dl.get_clip_rect_max()[1]
            y = imgui.get_mouse_pos()[1]
            margin = min(28.0, (high - low) * .15)
            delta = y - (low + margin) if y < low + margin else y - (high - margin) if y > high - margin else 0.0
            if delta:
                amount = max(-600.0, min(600.0, delta * 16.0)) * io.delta_time
                imgui.set_scroll_y(max(0.0, min(imgui.get_scroll_max_y(), imgui.get_scroll_y() + amount)))
