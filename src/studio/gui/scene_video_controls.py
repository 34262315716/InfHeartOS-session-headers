"""Screen-space transport controls for the active scene video canvas."""

from __future__ import annotations

import math

from slimgui import imgui

from .display_scale import ui_unit
from . import effects_policy
from .media_transport import draw_transport_glyph, transport_visuals
from .asset_drag import scene_object_screen_rect
from .app.themes import get_theme, state
from .paint import BoxStyle, WidgetState, paint_box, stroke_layers
from .tooltip import draw_item_tooltip
from .viewport_regions import get_chrome_insets
from ..component.tool_bar import resolve_tool_bar_theme
from ...i18n import _T
from ...utils.canvas_type import is_video_canvas_object


def video_time_label(seconds):
    try:
        seconds = float(seconds)
        seconds = seconds if math.isfinite(seconds) else 0.0
    except (TypeError, ValueError):
        seconds = 0.0
    centiseconds = max(0, int(seconds * 100 + 1e-5))
    minutes, remainder = divmod(centiseconds, 6000)
    seconds, fraction = divmod(remainder, 100)
    return f"{minutes}:{seconds:02d}.{fraction:02d}"


def video_controls_position(board, safe, blockers=(), size=(480.0, 44.0), *, min_width=340.0, gap=8.0):
    """Prefer the board's lower edge, then its upper edge, avoiding HUDs."""
    sx1, sy1, sx2, sy2 = safe
    width, height = min(size[0], sx2 - sx1), size[1]
    if width < min_width or sy2 - sy1 < height:
        return None
    (x1, y1), (x2, y2) = board
    visible = max(x1, sx1), max(y1, sy1), min(x2, sx2), min(y2, sy2)
    if visible[0] >= visible[2] or visible[1] >= visible[3]:
        return None
    if any(bx1 <= visible[0] and by1 <= visible[1] and bx2 >= visible[2] and by2 >= visible[3]
           for bx1, by1, bx2, by2 in blockers):
        return None
    clamp_x = lambda x: max(sx1, min(x, sx2 - width))
    center = clamp_x((visible[0] + visible[2] - width) * 0.5)
    xs = [center]
    for bx1, _by1, bx2, _by2 in blockers:
        xs.extend((clamp_x(bx1 - width - gap), clamp_x(bx2 + gap)))
    xs = sorted(set(xs), key=lambda x: abs(x - center))
    ys = [y2 + gap, y1 - height - gap]
    # Very large boards can span both viewport edges. Keep controls reachable.
    ys.extend((max(sy1, min(ys[0], sy2 - height)), max(sy1, min(ys[1], sy2 - height))))
    # A short viewport can leave a usable strip between the header and cards
    # even when both board-edge positions are covered. Prefer a gap, then an
    # exact edge fit; the controls retain their full text and hit dimensions.
    for clearance in (gap, 0.0):
        candidates = [value for _bx1, by1, _bx2, by2 in blockers
                      for value in (by2 + clearance, by1 - height - clearance)]
        ys.extend(sorted(set(candidates), key=lambda y: min(abs(y - ys[0]), abs(y - ys[1]))))
    for y in ys:
        if not sy1 <= y <= sy2 - height:
            continue
        for x in xs:
            if any(x < bx2 and x + width > bx1 and y < by2 and y + height > by1
                   for bx1, by1, bx2, by2 in blockers):
                continue
            return x, y, width, height
    return None


class SceneVideoControls:
    """Mouse-only UI; transport state and playback ownership live in the player."""

    def __init__(self, app):
        self.app = app
        # Public geometry for event routing and foreground interaction checks.
        self.rects = {}
        self.hovered = False
        self._object = None
        self._object_key = None
        self._scrubbing = False
        self._last_seek_seconds = None
        self._theme_source = None
        self._theme_unit = None
        self._visual_cache = None
        self._seek_box = None
        self._time_width_key = None
        self._time_width = 0.0
        self._time_width_font = None

    @property
    def player(self):
        return self.app.scene_video_player

    def _blocked(self):
        overlay = getattr(self.app, "overlay_manager", None)
        return bool(
            getattr(overlay, "native_popup_active", False)
            or getattr(overlay, "native_popup_open", False)
            or getattr(getattr(self.app, "welcome_hub", None), "visible", False)
            or getattr(getattr(self.app, "asset_drag", None), "payload", None) is not None
        )

    def _selected_object(self, context):
        obj = getattr(context, "object", None)
        try:
            if (getattr(context, "mode", None) == "OBJECT" and obj is not None
                    and obj.select_get() and obj.visible_get() and is_video_canvas_object(obj)):
                return obj
        except (ReferenceError, RuntimeError):
            pass
        return None

    def shutdown(self):
        self.player.set_controls_hover(self.app.context, None, False)
        self.rects.clear()
        self.hovered = self._scrubbing = False
        self._object = self._object_key = None
        self._last_seek_seconds = None
        self._time_width_key = None
        self._time_width_font = None

    def stale_hover_at(self, position):
        return (self.hovered and not self._scrubbing and not self._blocked()
                and position is not None and not self.hit_test(position))

    def _visuals(self, unit):
        self._visual_cache = transport_visuals(unit)
        return self._visual_cache

    def hit_test(self, position):
        bounds = self.rects.get("bounds")
        if position is None or bounds is None or self._blocked():
            return False
        (x1, y1), (x2, y2) = bounds
        return x1 <= position[0] <= x2 and y1 <= position[1] <= y2

    def update_event(self, context, event):
        obj = self._selected_object(context)
        if obj is None or self._blocked() or obj.as_pointer() != self._object_key:
            self.shutdown()
            return
        if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE", "LEFTMOUSE", "RIGHTMOUSE", "MIDDLEMOUSE"}:
            position = self.app.event_imgui_mouse_position(event)
            hovered = self.hit_test(position) or self._scrubbing
            self.player.set_controls_hover(context, obj, hovered)

    def viewport_passthrough(self, event):
        """Hovering this transport must not claim viewport keys or navigation."""
        if event is None or self._blocked() or not self.hovered:
            return False
        position = self.app.event_imgui_mouse_position(event)
        if position is not None and not self.hit_test(position):
            return False
        if self.app.io.want_text_input or (imgui.is_any_item_active() and not self._scrubbing):
            return False
        if event.type in {"LEFTMOUSE", "MOUSEMOVE", "INBETWEEN_MOUSEMOVE"}:
            return False
        return True

    def _placement(self, board, text_scale=1.0):
        app = self.app
        scale = max(float(app.screen_scale), 1e-6)
        unit = ui_unit(scale)
        insets = get_chrome_insets()
        # Blender's chrome insets are physical pixels; the breathing room is
        # a UI dimension. Keep these conversions separate from the board.
        safe = (insets.left / scale + 6 * unit, insets.top / scale + 6 * unit,
                app.screen_width - insets.right / scale - 6 * unit,
                app.screen_height - insets.bottom / scale - 6 * unit)
        blockers = []
        for owner, attribute in (("studio_shell", "win_rect"), ("history_panel", "window_rect"),
                                 ("sidebar_panel", "win_rect"), ("user_status_bar", "window_rect"),
                                 ("role_command_bar", "window_rect")):
            bounds = getattr(getattr(app, owner, None), attribute, None)
            if bounds is not None:
                x, y, width, height = bounds
                if width > 0 and height > 0:
                    blockers.append((x, y, x + width, y + height))
        for name in ("_tool_bar_window_rect", "_os_header_rect", "_studio_mode_bar_rect"):
            bounds = app.__dict__.get(name)
            if bounds is not None:
                x, y, width, height = bounds
                blockers.append((x, y, x + width, y + height))
        # The object action rail publishes this frame's bounds before transport
        # placement. Keep the full seek track and time label clear of its window.
        rail = app.__dict__.get("_scene_asset_handle_rect")
        if rail is not None:
            (x1, y1), (x2, y2) = rail
            if x2 > x1 and y2 > y1:
                blockers.append((x1, y1, x2, y2))
        activity = app.__dict__.get("activity_island")
        if activity is not None:
            for bounds in (activity.window_rect, activity.header_rect, activity.detail_rect):
                if bounds is not None:
                    x, y, width, height = bounds
                    blockers.append((x, y, x + width, y + height))
        if getattr(app, "_world_env_panel_was_visible", False):
            pos, size = getattr(app, "_world_env_pos", None), getattr(app, "_world_env_size", None)
            if pos is not None and size is not None:
                blockers.append((pos[0], pos[1], pos[0] + size[0], pos[1] + size[1]))
        for x, y, width, height in getattr(app, "_board_nav_surface_rects", ()):
            if width > 0 and height > 0:
                blockers.append((x, y, x + width, y + height))
        # Cards publish their separate native window rectangles in this frame.
        # The hand alone also owns its raised-card space and antialias gutter;
        # the gap between the context panel and footer remains usable scene.
        cards = getattr(app, "action_cards", None)
        card_rects = list(getattr(cards, "rects", ()))
        hand = getattr(cards, "hand_rect", None)
        if hand:
            x, y, width, height = hand
            gutter = 3 / scale
            card_rects.append((x - gutter, y - gutter, width + 2 * gutter, height + 2 * gutter))
        for x, y, width, height in card_rects:
            if width > 0 and height > 0:
                blockers.append((x, y, x + width, y + height))
        if text_scale > 1.0:
            height = max(84.0, 47.0 + 25.0 * text_scale + 8.0) * unit
            return video_controls_position(board, safe, blockers, (480 * unit, height),
                                           min_width=180 * unit, gap=8 * unit)
        placement = video_controls_position(board, safe, blockers, (480 * unit, 44 * unit),
                                            min_width=340 * unit, gap=8 * unit)
        if placement is None and safe[2] - safe[0] < 340 * unit:
            # Keep transport and seeking reachable on a narrow high-DPI view
            # by using two rows instead of reducing the font or hit targets.
            placement = video_controls_position(board, safe, blockers, (480 * unit, 84 * unit),
                                                min_width=180 * unit, gap=8 * unit)
        return placement

    def _button(self, key, tooltip, action, *, pause=False, enabled=True):
        lo, hi = self.rects[key]
        imgui.set_cursor_screen_pos(lo)
        imgui.begin_disabled(not enabled)
        clicked = imgui.invisible_button("##video_" + key, (hi[0] - lo[0], hi[1] - lo[1]))
        # A disabled button still says why, such as the mute Efficient mode holds.
        hovered = imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED)
        dl = imgui.get_window_draw_list()
        unit = (hi[0] - lo[0]) / 28
        visuals = self._visual_cache
        paint_box(dl, lo, hi, visuals["playing" if key == "play" and pause else "button"],
                  WidgetState(hovered=hovered, active=imgui.is_item_active()))
        color = imgui.get_color_u32(visuals["text" if enabled else "disabled"])
        draw_transport_glyph(dl, lo, hi, key, pause, self.__dict__.get("_play_status", ""), color, unit)
        if hovered:
            draw_item_tooltip(self.app, _T(tooltip), hover_key=f"scene:video:{key}")
        imgui.end_disabled()
        if clicked:
            action()

    def draw(self):
        context = self.app.context
        self.player.sync_selection(context)
        obj = self._selected_object(context)
        if not self._blocked():
            self._draw_hover_status(context)
        if obj is None or self._blocked():
            self.shutdown()
            return
        board = scene_object_screen_rect(self.app, obj)
        placement = self._placement(board, imgui.get_style().font_scale_main) if board else None
        if placement is None:
            self.shutdown()
            return
        key = obj.as_pointer()
        if key != self._object_key:
            self.shutdown()
            self._object, self._object_key = obj, key
        state = self.player.state_for(obj)
        unit = ui_unit(self.app.screen_scale)
        self._visuals(unit)
        font = getattr(getattr(self.app, "font_manager", None), "medium_font", None) or imgui.get_font()
        imgui.push_font(font, 14 * unit)
        try:
            self._draw_window(obj, state, placement, unit, font)
        finally:
            imgui.pop_font()

    def _draw_hover_status(self, context):
        feedback = self.player.hover_status(context)
        if not feedback:
            return
        obj, message, _error = feedback
        board = scene_object_screen_rect(self.app, obj)
        if board is None:
            return
        unit = ui_unit(self.app.screen_scale)
        self._visuals(unit)
        label = _T(message)
        font = imgui.get_font()
        imgui.push_font(font, 12 * unit)
        try:
            width = min(self.app.screen_width - 16 * unit, imgui.calc_text_size(label)[0] + 20 * unit)
            height = min(max(28 * unit, imgui.get_text_line_height() + 14 * unit),
                         self.app.screen_height - 16 * unit)
            if width <= 0 or height <= 0:
                return
            x = max(8 * unit, min((board[0][0] + board[1][0] - width) / 2, self.app.screen_width - width - 8 * unit))
            y = max(8 * unit, min(board[1][1] + 8 * unit, self.app.screen_height - height - 8 * unit))
            flags = (imgui.WindowFlags.NO_DECORATION | imgui.WindowFlags.NO_SAVED_SETTINGS |
                     imgui.WindowFlags.NO_INPUTS | imgui.WindowFlags.NO_BACKGROUND |
                     imgui.WindowFlags.NO_FOCUS_ON_APPEARING | imgui.WindowFlags.NO_NAV)
            imgui.set_next_window_pos((x, y), imgui.Cond.ALWAYS)
            imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
            imgui.begin("##SceneVideoHoverStatus", False, flags)
            try:
                dl = imgui.get_window_draw_list()
                paint_box(dl, (x, y), (x + width, y + height), self._visual_cache["chrome"])
                dl.add_text((x + 10 * unit, y + 7 * unit), imgui.get_color_u32(self._visual_cache["text"]), label)
            finally:
                imgui.end()
        finally:
            imgui.pop_font()

    def _draw_window(self, obj, state, placement, unit, font):
        context = self.app.context
        x, y, width, height = placement
        compact = height > 60 * unit
        self.rects = {"bounds": ((x, y), (x + width, y + height))}
        for index, name in enumerate(("rewind", "previous", "play", "next", "mute")):
            bx = x + (7 + index * 32) * unit
            self.rects[name] = ((bx, y + 7 * unit), (bx + 28 * unit, y + 37 * unit))
        duration = max(0.0, float(state.get("duration", 0.0)))
        total_label = video_time_label(duration)
        status = ("Video unavailable" if state.get("error") else "Loading video..." if state.get("loading")
                  else "Video ended" if state.get("ended") else "Playing" if state.get("playing") else "Paused")
        status_text = _T(status)
        # Keep seek geometry stable when the current minute gains a digit.
        # The total duration label changes only when playback metadata changes;
        # avoid remeasuring the same string on every frame while preserving
        # invalidation for scale or font changes.
        time_width_key = (total_label, status_text, unit, compact, imgui.get_font_size())
        if (
            time_width_key != self._time_width_key
            or font is not self._time_width_font
        ):
            time_width = imgui.calc_text_size(total_label if compact else total_label + " / " + total_label)[0]
            imgui.push_font(font, 11 * unit)
            try:
                status_width = imgui.calc_text_size(status_text)[0]
            finally:
                imgui.pop_font()
            self._time_width = max(time_width, status_width)
            self._time_width_key = time_width_key
            self._time_width_font = font
        time_width = self._time_width
        seek_top = y + (47 if compact else 7) * unit
        self._seek_box = ((x + (7 if compact else 171) * unit, seek_top),
                          (x + width - time_width - 16 * unit, seek_top + 30 * unit))
        self.rects["seek"] = ((self._seek_box[0][0] + 7 * unit, seek_top + unit),
                              (self._seek_box[1][0] - 7 * unit, seek_top + 29 * unit))
        flags = (imgui.WindowFlags.NO_DECORATION | imgui.WindowFlags.NO_SAVED_SETTINGS |
                 imgui.WindowFlags.NO_MOVE | imgui.WindowFlags.NO_SCROLLBAR |
                 imgui.WindowFlags.NO_FOCUS_ON_APPEARING | imgui.WindowFlags.NO_NAV |
                 imgui.WindowFlags.NO_BRING_TO_FRONT_ON_FOCUS | imgui.WindowFlags.NO_BACKGROUND)
        imgui.set_next_window_pos((x, y), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0, 0))
        imgui.push_style_var(imgui.StyleVar.WINDOW_ROUNDING, 8 * unit)
        try:
            imgui.begin("##SceneVideoControls", False, flags)
            try:
                paint_box(imgui.get_window_draw_list(), *self.rects["bounds"], self._visual_cache["chrome"])
                self._button("rewind", "Go to beginning", lambda: self.player.rewind(obj))
                self._button("previous", "Previous frame", lambda: self.player.step_frame(obj, -1),
                             enabled=not state.get("loading", False))
                requested = state.get("play_requested", state.get("playing", False))
                self._play_status = "error" if state.get("error") else "loading" if state.get("loading") else ""
                play_tip = "Retry video" if state.get("error") else "Pause video" if requested else "Play video"
                self._button("play", play_tip, lambda: self.player.toggle_play(obj), pause=requested)
                self._button("next", "Next frame", lambda: self.player.step_frame(obj, 1),
                             enabled=not state.get("loading", False))
                muted, silenced = state.get("muted", False), effects_policy.media_muted()
                self._button("mute", "Efficient mode mutes all playback" if silenced
                             else "Unmute video" if muted else "Mute video",
                             lambda: self.player.toggle_mute(obj), pause=muted or silenced, enabled=not silenced)
                display_position = self._draw_seek(obj, state, duration)
                label = video_time_label(display_position)
                if not compact:
                    label += " / " + total_label
                text_top = y + (45 if compact else 5) * unit
                imgui.set_cursor_screen_pos((x + width - time_width - 9 * unit, text_top))
                imgui.push_style_color(imgui.Col.TEXT, self._visual_cache["muted"])
                imgui.text(label)
                imgui.pop_style_color()
                dl = imgui.get_window_draw_list()
                status_y = text_top + imgui.get_text_line_height() + 2 * unit
                imgui.push_font(font, 11 * unit)
                try:
                    dl.add_text(font, imgui.get_font_size(), (x + width - time_width - 9 * unit, status_y),
                                imgui.get_color_u32(self._visual_cache["muted"]), status_text)
                finally:
                    imgui.pop_font()
                if state.get("error") and self.hit_test(tuple(imgui.get_io().mouse_pos)) and imgui.is_window_hovered():
                    draw_item_tooltip(
                        self.app, _T("Video unavailable"),
                        (str(state["error"]), _T("Click play to retry.")),
                        hover_key="scene:video:error",
                    )
                self.hovered = imgui.is_window_hovered() or self._scrubbing
                self.player.set_controls_hover(context, obj, self.hovered)
            finally:
                imgui.end()
        finally:
            imgui.pop_style_var(2)

    def _draw_seek(self, obj, state, duration):
        lo, hi = self.rects["seek"]
        unit = ui_unit(self.app.screen_scale)
        imgui.set_cursor_screen_pos(lo)
        imgui.invisible_button("##VideoSeek", (max(1, hi[0] - lo[0]), hi[1] - lo[1]))
        hovered, active = imgui.is_item_hovered(), imgui.is_item_active()
        mouse = imgui.get_io().mouse_pos
        fraction = max(0.0, min(1.0, (mouse[0] - lo[0]) / max(1, hi[0] - lo[0])))
        seconds = duration * fraction
        was_scrubbing = self._scrubbing
        if duration > 0 and active and imgui.is_mouse_down(imgui.MouseButton.LEFT):
            if not self._scrubbing or seconds != self._last_seek_seconds:
                self.player.seek(obj, seconds, commit=True)
            self._scrubbing = True
            self._last_seek_seconds = seconds
        elif self._scrubbing:
            if seconds != self._last_seek_seconds:
                self.player.seek(obj, seconds, commit=True)
            self._scrubbing = False
        # The decoder resolves requests asynchronously to real presentation
        # timestamps.  While the pointer owns the scrub, rendering that
        # readback makes the thumb alternate between the mouse target and an
        # older/adjacent decoded frame.  Keep the gesture value authoritative
        # through its release frame, then resume normal player readback.
        if self._scrubbing or was_scrubbing:
            position = self._last_seek_seconds if self._last_seek_seconds is not None else seconds
        else:
            position = state.get("requested_position", state.get("position", 0.0))
        progress = max(0.0, min(1.0, position / duration)) if duration > 0 else 0.0
        cy = (lo[1] + hi[1]) / 2
        dl = imgui.get_window_draw_list()
        visuals = self._visual_cache
        paint_box(dl, *self._seek_box, visuals["seek"])
        dl.add_line((lo[0], cy), (hi[0], cy), imgui.get_color_u32(visuals["track"]), 4 * unit)
        color = imgui.get_color_u32(visuals["progress"])
        px = lo[0] + (hi[0] - lo[0]) * progress
        dl.add_line((lo[0], cy), (px, cy), color, 4 * unit)
        dl.add_circle_filled((px, cy), 4 * unit, imgui.get_color_u32(visuals["thumb"]))
        if hovered:
            dl.add_circle((lo[0] + (hi[0] - lo[0]) * fraction, cy), 5 * unit,
                          imgui.get_color_u32(visuals["muted"]), 16, unit)
            draw_item_tooltip(
                self.app, video_time_label(duration * fraction),
                (_T("Click or drag to seek and pause."),),
                hover_key="scene:video:seek",
            )
        return position
