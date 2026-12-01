from __future__ import annotations

import math
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

from slimgui import imgui

from ..gui.app.animation import AnimationSystem, Easing, Parallel, Tween
from ..gui.app.themes import get_theme
from ..gui.control_glyphs import draw_control_glyph
from ..gui.line_break import first_fitting, wrap_lines
from ..gui.paint import draw_smooth_rect, draw_smooth_rect_filled
from ..gui.texture import TexturePool
from ..gui.viewport_regions import get_chrome_insets

if TYPE_CHECKING:
    from .app import AIStudio


_MAX_VISIBLE = 5
_MAX_CHARS = 160
_MAX_LINES = 2
_MAX_WIDTH = 640.0
_MIN_TEXT_WIDTH = 24.0
_PADDING_X = 12.0
_PADDING_Y = 8.0
_GAP = 8.0
_ICON_SCALE = 0.70
_ICON_TEXT_GAP = 7.0
_BORDER_WIDTH = 1.0
_TEXT_SAFETY = 6.0
_BUTTON_PAD_X = 10.0
_BUTTON_GAP = 2.0
_ICON_BUTTON = 32.0
# Gap, the 1 px divider between the message and its actions, gap.
_DIVIDER_SPACE = 15.0
_ACTIONS_END_PAD = 4.0
_COUNTDOWN_HEIGHT = 2.0
_DRAG_THRESHOLD = 64.0
_ENTER_DURATION = 0.28
_EXIT_DURATION = 0.22
_RETURN_DURATION = 0.34
_AUTO_DISMISS_GAP = 0.16
_STATUS_PRIORITY = {"info": 0, "success": 1, "warning": 2, "error": 3}


_STATUS = {
    "info": {
        "icon": "common/status/info",
        "color": "accent",
        "duration": 4.0,
    },
    "success": {
        "icon": "common/status/check_success",
        "color": "success",
        "duration": 4.0,
    },
    "warning": {
        "icon": "common/status/warning",
        "color": "warning",
        "duration": 6.0,
    },
    "error": {
        "icon": "common/status/warning",
        "color": "danger",
        "duration": 6.0,
    },
}


def _clamp_text(text: str) -> str:
    text = " ".join(str(text or "").split())
    if len(text) <= _MAX_CHARS:
        return text
    return text[: _MAX_CHARS - 3].rstrip() + "..."


def _wrap_text(text: str, max_width: float, calc_text_size: Callable[[str], tuple[float, float]]) -> list[str]:
    """Wrap where the script allows a break and cap the visible toast at two lines."""
    text = _clamp_text(text)
    if not text:
        return []
    lines = list(wrap_lines(text, max_width, lambda value: calc_text_size(value)[0]))
    if len(lines) <= _MAX_LINES:
        return lines
    lines = lines[:_MAX_LINES]
    last = lines[-1].rstrip()
    while last and calc_text_size(last + "...")[0] > max_width:
        last = last[:-1].rstrip()
    lines[-1] = (last or "...") + "..."
    return lines


@dataclass(frozen=True)
class ToastLayout:
    """A toast's measured presentation; ``inline`` and ``folded`` index its action labels."""
    width: float
    lines: tuple[str, ...]
    inline: tuple[int, ...] = ()
    folded: tuple[int, ...] = ()
    button_widths: tuple[float, ...] = ()
    actions_width: float = 0.0


def _actions_width(button_widths: tuple[float, ...], folded: bool) -> float:
    """Divider, text buttons, the ⋯ menu when anything is folded, and the close button."""
    if not button_widths:
        return 0.0
    icons = 1 + folded
    return (_DIVIDER_SPACE + sum(button_widths) + _ICON_BUTTON * icons
            + _BUTTON_GAP * (len(button_widths) + icons - 1) + _ACTIONS_END_PAD)


def _toast_layout(
    text: str,
    short_text: str,
    count: int,
    labels: tuple[str, ...],
    viewport_width: float,
    content_leading: float,
    calc_text_size: Callable[[str], tuple[float, float]],
) -> ToastLayout:
    """Keep the toast on one line by collapsing before wrapping.

    Narrow space first folds every action but the last (Undo stays reachable)
    into ⋯, then switches to the short message; only then does the text wrap.
    """
    suffix = f"  x{count}" if count > 1 else ""
    chrome = _PADDING_X * 2 + content_leading + _TEXT_SAFETY
    widths = tuple(calc_text_size(label)[0] + _BUTTON_PAD_X * 2 for label in labels)
    # The message keeps _MAX_WIDTH; actions add their own width on wide screens.
    available = max(1.0, min(_MAX_WIDTH + _actions_width(widths, False), viewport_width - 32.0))
    last = len(labels) - 1
    stages: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = [(text, tuple(range(len(labels))), ())]
    if len(labels) > 1:
        stages.append((text, (last,), tuple(range(last))))
    if short_text and short_text != text:
        stages.append((short_text, stages[-1][1], stages[-1][2]))

    def room(inline: tuple[int, ...], folded: tuple[int, ...]) -> float:
        return available - chrome - _actions_width(tuple(widths[index] for index in inline), bool(folded))

    message, inline, folded = first_fitting(
        stages, lambda stage: calc_text_size(stage[0] + suffix)[0] <= room(stage[1], stage[2]))
    inline_widths = tuple(widths[index] for index in inline)
    actions = _actions_width(inline_widths, bool(folded))
    lines = tuple(_wrap_text(message + suffix, max(1.0, available - chrome - actions), calc_text_size)) or ("",)
    line_width = max(calc_text_size(line)[0] for line in lines)
    minimum = min(available, chrome + actions + _MIN_TEXT_WIDTH)
    width = min(available, max(minimum, line_width + chrome + actions))
    return ToastLayout(width, lines, inline, folded, inline_widths, actions)


class Bubble:
    LERP_SPEED = 14.0

    def __init__(self, anim_system: AnimationSystem, text: str, status: str, *,
                 action_label: str = "", action: Callable[[], None] | None = None,
                 more_actions: tuple[tuple[str, Callable[[], None]], ...] = (),
                 short_text: str = "") -> None:
        self.text = text
        self.short_text = short_text
        self.status = status if status in _STATUS else "info"
        spec = _STATUS[self.status]
        self.icon = spec["icon"]
        self.duration = float(spec["duration"])
        self.action_label, self.action = str(action_label), action
        # Secondary buttons follow the primary action; any of them ends the toast.
        self.more_actions = list(more_actions) if action is not None else []
        self.action_rect = None
        self.action_rects: list[tuple[tuple[float, float], tuple[float, float]]] = []
        if self.action is not None:
            self.duration = max(self.duration, 8.)
        self.count = 1
        self.created_at = time.time()
        self.expire_at = self.created_at + self.duration
        self.is_alive = True
        self.is_exiting = False
        self.dragging = False
        self.drag_start = (0.0, 0.0)
        self.drag_offset = [0.0, 0.0]
        self.target_offset = [0.0, 0.0]
        self.alpha = 0.0
        self.scale = 1.0
        self.target_y = 0.0
        self.stack_y = 0.0
        self.height = 0.0
        self.width = 0.0
        self.rect = (0.0, 0.0, 0.0, 0.0)
        self._animations = []
        self._anim_system = anim_system
        self._last_time = time.time()
        self._drag_origin_offset = (0.0, 0.0)
        self._start_enter()

    def _start_enter(self) -> None:
        self.drag_offset[1] = 22.0
        self._animations.append(
            self._anim_system.add(
                Parallel(
                    [
                        Tween(0.0, 1.0, _ENTER_DURATION, Easing.ease_out_quad, lambda v: setattr(self, "alpha", v)),
                        Tween(22.0, 0.0, _ENTER_DURATION, Easing.ease_out_back, lambda v: self.drag_offset.__setitem__(1, v)),
                    ]
                )
            )
        )

    def refresh(self) -> None:
        self.expire_at = time.time() + self.duration
        self.count += 1
        if self.is_exiting:
            self.is_exiting = False
            self.alpha = max(self.alpha, 0.7)

    def _stop_animations(self) -> None:
        for animation in self._animations:
            animation.stop()
        self._animations.clear()

    def _animate_to(self, target: tuple[float, float], duration: float, on_complete=None) -> None:
        self._stop_animations()
        start = tuple(self.drag_offset)
        animation = Parallel(
            [
                Tween(start[0], target[0], duration, Easing.ease_out_back, lambda v: self.drag_offset.__setitem__(0, v)),
                Tween(start[1], target[1], duration, Easing.ease_out_back, lambda v: self.drag_offset.__setitem__(1, v)),
            ]
        )
        if on_complete:
            animation.on_complete(on_complete)
        self._animations.append(self._anim_system.add(animation))

    def dismiss(self, direction: tuple[float, float] = (0.0, 1.0), immediate: bool = False) -> None:
        if not self.is_alive or self.is_exiting:
            return
        if immediate:
            self._stop_animations()
            self.is_alive = False
            self.is_exiting = True
            return
        self.is_exiting = True
        self.dragging = False
        self._stop_animations()
        length = math.hypot(*direction) or 1.0
        distance = max(self.width, self.height, 120.0) * 1.35
        target = (direction[0] / length * distance, direction[1] / length * distance)
        start = tuple(self.drag_offset)
        animation = Parallel(
            [
                Tween(start[0], target[0], _EXIT_DURATION, Easing.ease_out_quad, lambda v: self.drag_offset.__setitem__(0, v)),
                Tween(start[1], target[1], _EXIT_DURATION, Easing.ease_out_quad, lambda v: self.drag_offset.__setitem__(1, v)),
                Tween(self.alpha, 0.0, _EXIT_DURATION, Easing.ease_out_quad, lambda v: setattr(self, "alpha", v)),
            ]
        ).on_complete(lambda: setattr(self, "is_alive", False))
        self._animations.append(self._anim_system.add(animation))

    def return_to_stack(self) -> None:
        if self.is_exiting:
            return
        self._stop_animations()
        start = tuple(self.drag_offset)
        animation = Parallel(
            [
                Tween(start[0], 0.0, _RETURN_DURATION, Easing.ease_out_back, lambda v: self.drag_offset.__setitem__(0, v)),
                Tween(start[1], 0.0, _RETURN_DURATION, Easing.ease_out_back, lambda v: self.drag_offset.__setitem__(1, v)),
                Tween(self.alpha, 1.0, _RETURN_DURATION, Easing.ease_out_quad, lambda v: setattr(self, "alpha", v)),
            ]
        )
        self._animations.append(self._anim_system.add(animation))

    def _update_drag(self) -> None:
        if not imgui.is_item_active() or not imgui.is_mouse_down(imgui.MouseButton.LEFT):
            if self.dragging and not imgui.is_mouse_down(imgui.MouseButton.LEFT):
                dx, dy = self.drag_offset
                self.dragging = False
                if imgui.is_mouse_released(imgui.MouseButton.LEFT) and math.hypot(dx, dy) >= _DRAG_THRESHOLD:
                    self.dismiss((dx, dy))
                else:
                    self.return_to_stack()
            return
        mouse = imgui.get_mouse_pos()
        if not self.dragging:
            self._stop_animations()
            self.dragging = True
            self.drag_start = mouse
            self._drag_origin_offset = tuple(self.drag_offset)
        self.drag_offset[0] = self._drag_origin_offset[0] + mouse[0] - self.drag_start[0]
        self.drag_offset[1] = self._drag_origin_offset[1] + mouse[1] - self.drag_start[1]
        distance = math.hypot(self.drag_offset[0], self.drag_offset[1])
        self.alpha = max(0.35, 1.0 - distance / max(self.width, self.height, 1.0) * 0.45)

    def invoke_action(self, app: "AIStudio", index: int = 0) -> None:
        """Queue once: a toast action must not mutate Blender during draw."""
        if self.action is None or not self.is_alive or self.is_exiting:
            return
        callbacks = [self.action, *(callback for _label, callback in self.more_actions)]
        callback = callbacks[min(max(index, 0), len(callbacks) - 1)]
        self.action, self.more_actions = None, []
        app.schedule_action(lambda context: callback())
        self.dismiss()

    def draw(self, app: "AIStudio", stack_y: float) -> None:
        if not self.is_alive:
            return
        self.target_y = stack_y
        now = time.time()
        frame_time = now - self._last_time
        dt = min(frame_time, 0.05)
        self._last_time = now
        self.stack_y += (self.target_y - self.stack_y) * min(1.0, self.LERP_SPEED * dt)
        display_w, display_h = app.io.display_size
        calc = imgui.calc_text_size
        line_h = imgui.get_text_line_height_with_spacing()
        # Toast marks are deliberately smaller than ordinary panel icons so
        # they read as a status cue instead of a second focal point.
        font_size = imgui.get_font_size()
        icon_size = min(20.0, max(14.0, font_size * _ICON_SCALE))
        labels = (self.action_label, *(label for label, _callback in self.more_actions)) if self.action is not None else ()
        layout = _toast_layout(self.text, self.short_text, self.count, labels, display_w,
                               icon_size + _ICON_TEXT_GAP, calc)
        self.width = layout.width
        self.height = line_h * len(layout.lines) + _PADDING_Y * 2

        base_x = (display_w - self.width) * 0.5
        # 底部 chrome(资产架/翻转到底部的标题栏)后绘于 ImGui 之上, toast 需退让。
        bottom_inset = get_chrome_insets().bottom / max(app.screen_scale, 1e-6)
        # A viewport tool's shortcut strip and sources keep the scene's bottom edge.
        tool_hud = app.__dict__.get("scene_tool_hud")
        if tool_hud is not None:
            bottom_inset = max(bottom_inset, tool_hud.reserved_bottom)
        base_y = display_h - bottom_inset - 22.0 - self.height + self.stack_y
        x = base_x + self.drag_offset[0]
        y = base_y + self.drag_offset[1]
        self.rect = (x, y, x + self.width, y + self.height)

        imgui.set_next_window_pos((x, y), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((self.width, self.height), imgui.Cond.ALWAYS)
        flags = (
            imgui.WindowFlags.NO_RESIZE
            | imgui.WindowFlags.NO_COLLAPSE
            | imgui.WindowFlags.NO_TITLE_BAR
            | imgui.WindowFlags.NO_SAVED_SETTINGS
            | imgui.WindowFlags.NO_SCROLLBAR
            | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE
            | imgui.WindowFlags.NO_BACKGROUND
            | imgui.WindowFlags.NO_MOVE
            # A newly-created toast must not steal focus from an open popup.
            | imgui.WindowFlags.NO_FOCUS_ON_APPEARING
        )
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0.0, 0.0))
        # NO_BACKGROUND does not suppress a theme window border.  Explicitly
        # remove it so a parent/theme accent cannot appear as a stray left bar.
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0.0)
        opened = imgui.begin(f"##BAS_Toast_{id(self)}", False, flags)[0]
        self.action_rect = None
        self.action_rects = []
        if opened:
            imgui.invisible_button(f"##drag_{id(self)}", (max(1., self.width - layout.actions_width), self.height))
            self._update_drag()
            menu_id = f"##toast_more_{id(self)}"
            # A pointer over the toast, or its open ⋯ menu, pauses the countdown.
            if imgui.is_window_hovered() or imgui.is_popup_open(menu_id):
                self.expire_at += frame_time
            theme = get_theme()
            palette = theme.palette
            color = getattr(palette, _STATUS[self.status]["color"], palette.accent)
            dl = imgui.get_window_draw_list()
            pmin = imgui.get_window_pos()
            pmax = (pmin[0] + self.width, pmin[1] + self.height)
            # Warning and error toasts get a restrained breathing tint. Keep
            # the effect in the themed surface color space so it remains
            # legible across light and dark palettes.
            pulse = 0.0
            if self.status in {"warning", "error"} and not self.dragging:
                pulse = 0.5 + 0.5 * math.sin((now - self.created_at) * 4.0)
            tint = 0.025 + 0.055 * pulse if pulse else 0.0
            bg_rgb = tuple(
                palette.surface_raised[index] * (1.0 - tint) + color[index] * tint
                for index in range(3)
            )
            bg = imgui.get_color_u32((*bg_rgb, 0.96 * self.alpha))
            draw_smooth_rect_filled(
                dl,
                pmin,
                pmax,
                bg,
                theme.radius.card,
                target="surfaces",
            )
            draw_smooth_rect(
                dl,
                pmin,
                pmax,
                imgui.get_color_u32((*palette.border[:3], 0.72 * self.alpha)),
                theme.radius.card,
                _BORDER_WIDTH,
                target="surfaces",
            )
            icon = TexturePool.get_tex_id(self.icon)
            first_line_y = pmin[1] + _PADDING_Y
            text_y_offset = max(0.0, (line_h - font_size) * 0.5)
            icon_pos = (
                pmin[0] + _PADDING_X,
                first_line_y + max(0.0, (line_h - icon_size) * 0.5),
            )
            dl.add_image(icon, icon_pos, (icon_pos[0] + icon_size, icon_pos[1] + icon_size), col=imgui.get_color_u32((*color[:3], self.alpha)))
            text_col = imgui.get_color_u32((*palette.text[:3], self.alpha))
            text_x = icon_pos[0] + icon_size + _ICON_TEXT_GAP
            for index, line in enumerate(layout.lines):
                dl.add_text((text_x, first_line_y + line_h * index + text_y_offset), text_col, line)
            if labels:
                self._draw_actions(app, dl, layout, labels, menu_id, pmin, pmax, now)
        imgui.end()
        imgui.pop_style_var()
        imgui.pop_style_var()

    def _draw_actions(self, app: "AIStudio", dl: imgui.DrawList, layout: ToastLayout, labels: tuple[str, ...],
                      menu_id: str, pmin: tuple[float, float], pmax: tuple[float, float], now: float) -> None:
        """Text buttons after a divider: the suggested first action in accent, then ⋯ and close."""
        theme = get_theme()
        palette = theme.palette
        alpha = self.alpha
        x = pmax[0] - layout.actions_width
        divider_x = x + (_DIVIDER_SPACE - 1.0) * 0.5
        dl.add_line((divider_x, pmin[1] + 9.0), (divider_x, pmax[1] - 9.0),
                    imgui.get_color_u32((*palette.border[:3], 0.9 * alpha)), 1.0)
        x += _DIVIDER_SPACE
        button_h = min(28.0, self.height - 10.0)
        top = pmin[1] + (self.height - button_h) * 0.5
        bottom = top + button_h
        clicked_index = -1
        for index, width in zip(layout.inline, layout.button_widths):
            lo, hi = (x, top), (x + width, bottom)
            imgui.set_cursor_screen_pos(lo)
            if imgui.invisible_button(f"##action_{id(self)}_{index}", (width, button_h)):
                clicked_index = index
            self.action_rects.append((lo, hi))
            if index == 0:
                self.action_rect = (lo, hi)
            ink = palette.accent if index == 0 else palette.text
            if imgui.is_item_hovered():
                strength = 0.16 if index == 0 else 0.08
                draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32((*ink[:3], strength * alpha)),
                                        theme.radius.control, target="controls")
            size = imgui.calc_text_size(labels[index])
            dl.add_text(((lo[0] + hi[0] - size[0]) * 0.5, (top + bottom - size[1]) * 0.5),
                        imgui.get_color_u32((*ink[:3], alpha)), labels[index])
            x = hi[0] + _BUTTON_GAP
        if layout.folded:
            lo, hi = (x, top), (x + _ICON_BUTTON, bottom)
            imgui.set_cursor_screen_pos(lo)
            if imgui.invisible_button(f"##more_{id(self)}", (_ICON_BUTTON, button_h)):
                imgui.open_popup(menu_id)
            self._draw_icon_button(dl, "more", lo, hi, imgui.is_item_hovered() or imgui.is_popup_open(menu_id))
            imgui.set_next_window_pos((lo[0], top - 4.0), imgui.Cond.APPEARING, (0.0, 1.0))
            if imgui.begin_popup(menu_id):
                for index in layout.folded:
                    if imgui.selectable(labels[index] + f"##toast_fold_{index}")[0]:
                        clicked_index = index
                imgui.end_popup()
            x = hi[0] + _BUTTON_GAP
        lo, hi = (x, top), (x + _ICON_BUTTON, bottom)
        imgui.set_cursor_screen_pos(lo)
        closed = imgui.invisible_button(f"##close_{id(self)}", (_ICON_BUTTON, button_h))
        self._draw_icon_button(dl, "close", lo, hi, imgui.is_item_hovered())
        if not self.dragging:
            # The remaining time before the toast leaves on its own.
            progress = max(0.0, min(1.0, (self.expire_at - now) / max(self.duration, 1e-6)))
            inset = theme.radius.card
            y = pmax[1] - _BORDER_WIDTH - _COUNTDOWN_HEIGHT * 0.5
            x0, x1 = pmin[0] + inset, pmax[0] - inset
            if progress > 0.0 and x1 > x0:
                dl.add_line((x0, y), (x0 + (x1 - x0) * progress, y),
                            imgui.get_color_u32((*palette.accent[:3], 0.55 * alpha)), _COUNTDOWN_HEIGHT)
        if clicked_index >= 0:
            self.invoke_action(app, clicked_index)
        elif closed:
            self.dismiss((0.0, 1.0))

    def _draw_icon_button(self, dl: imgui.DrawList, glyph: str, lo: tuple[float, float],
                          hi: tuple[float, float], hovered: bool) -> None:
        theme = get_theme()
        palette = theme.palette
        if hovered:
            draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32((*palette.text[:3], 0.08 * self.alpha)),
                                    theme.radius.control, target="controls")
        ink = palette.text if hovered else palette.text_muted
        draw_control_glyph(dl, glyph, lo, hi, (*ink[:3], self.alpha),
                           icon_size=max(14.0, imgui.get_font_size() * 0.72))


class BubbleMessage:
    def __init__(self, text: str, status: str = "info", *, action_label: str = "",
                 action: Callable[[], None] | None = None,
                 more_actions: tuple[tuple[str, Callable[[], None]], ...] = (),
                 short_text: str = "") -> None:
        self.text = _clamp_text(text)
        self.short_text = _clamp_text(short_text)
        self.status = status if status in _STATUS else "info"
        self.action_label, self.action = str(action_label), action
        self.more_actions = tuple(more_actions)


class BubbleLogger:
    MAX_VISIBLE = _MAX_VISIBLE

    def __init__(self, app: "AIStudio") -> None:
        self.app = app
        self.animation_system = app.animation_system
        self.bubbles: OrderedDict[BubbleMessage, Bubble] = OrderedDict()
        self.messages: list[BubbleMessage] = []
        self._next_auto_dismiss_at = 0.0

    def _push(self, message: str, status: str, *, action_label: str = "",
               action: Callable[[], None] | None = None,
               more_actions: tuple[tuple[str, Callable[[], None]], ...] = (),
               short_text: str = "") -> None:
        text = _clamp_text(message)
        if not text:
            return
        for pending in self.messages:
            if pending.text == text and pending.status == status and pending.action is None and action is None:
                pending.count = getattr(pending, "count", 1) + 1
                return
        for bubble in self.bubbles.values():
            if bubble.text == text and bubble.status == status and bubble.is_alive and not bubble.is_exiting and bubble.action is None and action is None:
                bubble.refresh()
                return
        while len(self.messages) + len(self.bubbles) >= self.MAX_VISIBLE:
            if not self._make_room(status):
                return
        self.messages.append(BubbleMessage(text, status, action_label=action_label, action=action,
                                           more_actions=more_actions, short_text=short_text))

    def push_action_message(self, message: str, label: str, action: Callable[[], None],
                            *, status: str = "info") -> None:
        self._push(message, status, action_label=label, action=action)

    def push_actions_message(self, message: str, actions: tuple[tuple[str, Callable[[], None]], ...],
                             *, status: str = "info", short: str = "") -> None:
        """A toast with a suggested first action and quieter alternatives after it.

        ``short`` replaces ``message`` when the toast would otherwise wrap; narrow
        toasts fold every action but the last into ⋯ before using it.
        """
        if not actions:
            self._push(message, status, short_text=short)
            return
        (label, action), more = actions[0], tuple(actions[1:])
        self._push(message, status, action_label=label, action=action, more_actions=more, short_text=short)

    def _make_room(self, incoming_status: str) -> bool:
        incoming_priority = _STATUS_PRIORITY[incoming_status]
        candidates = [
            (message, _STATUS_PRIORITY[message.status], "active")
            for message in self.bubbles
        ]
        candidates.extend(
            (message, _STATUS_PRIORITY[message.status], "pending")
            for message in self.messages
        )
        eligible = [candidate for candidate in candidates if candidate[1] <= incoming_priority]
        if not eligible:
            return False
        lowest_priority = min(priority for _, priority, _ in eligible)
        message, _, location = next(
            candidate for candidate in eligible if candidate[1] == lowest_priority
        )
        if location == "active":
            bubble = self.bubbles.pop(message)
            bubble.dismiss(immediate=True)
        else:
            self.messages.remove(message)
        return True

    def push_info_message(self, message: str) -> None:
        self._push(message, "info")

    def push_success_message(self, message: str) -> None:
        self._push(message, "success")

    def push_warning_message(self, message: str) -> None:
        self._push(message, "warning")

    def push_error_message(self, message: str) -> None:
        self._push(message, "error")

    def clear(self) -> None:
        for bubble in self.bubbles.values():
            bubble.dismiss(immediate=True)
        self.bubbles.clear()
        self.messages.clear()
        self._next_auto_dismiss_at = 0.0

    def draw_and_update(self) -> None:
        while self.messages:
            msg = self.messages.pop(0)
            bubble = Bubble(self.animation_system, msg.text, msg.status,
                            action_label=msg.action_label, action=msg.action,
                            more_actions=msg.more_actions, short_text=msg.short_text)
            bubble.count = getattr(msg, "count", 1)
            self.bubbles[msg] = bubble

        now = time.time()
        auto_exit_active = any(bubble.is_alive and bubble.is_exiting for bubble in self.bubbles.values())
        if not auto_exit_active and now >= self._next_auto_dismiss_at:
            expired = next(
                (
                    bubble
                    for bubble in self.bubbles.values()
                    if bubble.is_alive and not bubble.is_exiting and not bubble.dragging and now >= bubble.expire_at
                ),
                None,
            )
            if expired is not None:
                expired.dismiss((0.0, 1.0))
                self._next_auto_dismiss_at = now + _EXIT_DURATION + _AUTO_DISMISS_GAP

        for message, bubble in list(self.bubbles.items()):
            if not bubble.is_alive:
                self.bubbles.pop(message, None)

        offset = 0.0
        for message, bubble in list(self.bubbles.items()):
            if not bubble.is_alive:
                self.bubbles.pop(message, None)
                continue
            bubble.draw(self.app, offset)
            offset -= bubble.height + _GAP
