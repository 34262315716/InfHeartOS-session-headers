"""Typed native mail choices; state and business actions stay with the caller."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, NamedTuple

from slimgui import imgui

from ..app.themes.mail import mail_colors
from ..app.themes.scheme import Color
from ..paint import draw_centered_icon, draw_ellipsized_text
from ..settings_surfaces import draw_settings_selection_rim, draw_settings_surface
from ..tooltip import request_item_tooltip
from ..widgets import CustomWidgets


MailButtonKind = Literal["action", "choice", "feedback", "send"]
Point = tuple[float, float]
Rect = tuple[Point, Point]


@dataclass(frozen=True)
class MailChoice:
    key: str
    label: str
    count: int | None = None
    icon: str = ""


@dataclass(frozen=True)
class MailToggle:
    """An owner-held boolean drawn as a themed checkbox beside header actions."""
    identity: str
    label: str
    value: bool


@dataclass(frozen=True)
class MailAttach:
    """An icon-only attachment action placed directly before a send button."""
    identity: str
    icon: str
    tooltip: str
    enabled: bool = True


class MailSendClicks(NamedTuple):
    send: bool
    attach: bool = False
    tool: str = ""
    toggle: bool = False


class ComposerTopClicks(NamedTuple):
    back: bool
    selected: str | None


class ComposerToolClicks(NamedTuple):
    tool: str
    toggle: bool


class _SendRowLayout(NamedTuple):
    rows: int
    send_width: float
    tool_widths: tuple[float, ...]
    toggle_width: float
    height: float


@dataclass(frozen=True)
class MailCategory:
    key: str
    label: str
    description: str
    icon: str


class MailControls:
    """Shared 30-unit buttons, compact segments and responsive category cards.

    Inputs are localized by the owner. Methods reserve their own native items,
    return a click or selected key, and expose item bounds through ``regions``.
    No method changes data, marks mail read or starts a network request.
    """

    def __init__(self) -> None:
        self.font: imgui.Font | None = None
        self.strong_font: imgui.Font | None = None
        self.font_scale = 1.0
        self.regions: dict[str, Rect] = {}
        self._measurements: dict[tuple[str, float, float, bool], Point] = {}
        self._fonts: tuple[imgui.Font | None, imgui.Font | None] = (None, None)
        self._native_font_scale: Point = (0., 0.)

    def _font(self, strong: bool = False) -> imgui.Font:
        return ((self.strong_font or self.font) if strong else self.font) or imgui.get_font()

    def _measure(self, text: str, size: float, *, strong: bool = False,
                 width: float = 0.) -> Point:
        fonts = self._font(), self._font(True)
        style = imgui.get_style()
        native_scale = style.font_scale_main, style.font_scale_dpi
        if (self._fonts[0] is not fonts[0] or self._fonts[1] is not fonts[1]
                or self._native_font_scale != native_scale):
            self._fonts = fonts
            self._native_font_scale = native_scale
            self._measurements.clear()
        key = text, size * self.font_scale, width, strong
        result = self._measurements.get(key)
        if result is None:
            imgui.push_font(self._font(strong), key[1])
            try:
                result = tuple(imgui.calc_text_size(text or " ", wrap_width=width))
            finally:
                imgui.pop_font()
            if len(self._measurements) > 512:
                self._measurements.clear()
            self._measurements[key] = result
        return result

    def button_width(self, label: str, *, unit: float = 1., kind: MailButtonKind = "action",
                     icon: str = "", count: int | None = None, compact: bool = False) -> float:
        """Measure the exact font plus persistent icon and counter slots."""
        width = self._measure(label, (11 if compact else 12) * unit, strong=True)[0]
        width += (12 if compact else 20) * unit
        if icon:
            width += 24 * unit
        if count is not None:
            width += max(18 * unit, self._measure(str(max(0, count)), 11 * unit)[0] + 8 * unit) + 6 * unit
        return width

    def button_height(self, *, unit: float = 1., compact: bool = False) -> float:
        """Match the theme's 30-unit control row; grow only for larger fonts."""
        return max(30 * unit, (20 if compact else 22) * unit * self.font_scale)

    def composer_top_bar(self, identity: str, heading: str, recipient: str,
                         choices: tuple[MailChoice, ...], selected: str, back_label: str,
                         width: float, *, back_icon: str, unit: float = 1.,
                         enabled: bool = True) -> ComposerTopClicks:
        """Draw the heading, its recipient, category segments and the back button.

        The recipient follows the heading and the segments sit directly left of
        the back button.  When the heading and recipient would be squeezed, the
        segments wrap to a full-width row below.  ``enabled`` gates only the
        segments; going back always stays available.
        """
        colors = mail_colors()
        origin = tuple(imgui.get_cursor_screen_pos())
        gap = 8 * unit
        button_height = self.button_height(unit=unit)
        back_width = min(width * .52, self.button_width(back_label, unit=unit, icon=back_icon))
        cell = max((self.button_width(choice.label, unit=unit, kind="choice", compact=True,
                                      count=choice.count, icon=choice.icon) for choice in choices),
                   default=0.)
        # Padding 5 on each side and 3 between cells, plus slack so no cell stacks.
        segments_width = (10 * unit + len(choices) * cell + 3 * unit * (len(choices) - 1) + unit
                          if choices else 0.)
        segments_height = 10 * unit + self.button_height(unit=unit, compact=True) if choices else 0.
        heading_width = self._measure(heading, 16 * unit, strong=True)[0]
        recipient_width = self._measure(recipient, 12 * unit)[0] if recipient else 0.
        text_width = heading_width + (gap + recipient_width if recipient else 0.)
        inline = not choices or text_width + segments_width + back_width + 2 * gap <= width
        bar_height = max(button_height, segments_height if inline else 0.)
        back_x = origin[0] + width - back_width
        text_end = back_x - gap - (segments_width + gap if inline and choices else 0.)
        heading_hi = (max(origin[0] + 1., min(text_end, origin[0] + heading_width)),
                      origin[1] + bar_height)
        self._label(heading, origin, heading_hi, 16 * unit, colors.text, strong=True, align=(0., .5))
        self.regions[identity + ":heading"] = origin, heading_hi
        recipient_lo = heading_hi[0] + gap, origin[1]
        if recipient and text_end - recipient_lo[0] >= 24 * unit:
            recipient_hi = text_end, origin[1] + bar_height
            self._label(recipient, recipient_lo, recipient_hi, 12 * unit, colors.muted, align=(0., .5))
            self.regions[identity + ":recipient"] = recipient_lo, recipient_hi
        changed = None
        total_height = bar_height
        if choices:
            if inline:
                imgui.set_cursor_screen_pos((back_x - gap - segments_width,
                                             origin[1] + (bar_height - segments_height) * .5))
                changed = self.segments(identity, choices, selected, segments_width,
                                        unit=unit, enabled=enabled)
            else:
                imgui.set_cursor_screen_pos((origin[0], origin[1] + bar_height + 6 * unit))
                changed = self.segments(identity, choices, selected, width, unit=unit, enabled=enabled)
                lo, hi = self.regions[identity]
                total_height = bar_height + 6 * unit + hi[1] - lo[1]
        imgui.set_cursor_screen_pos((back_x, origin[1] + (bar_height - button_height) * .5))
        back = self.button(identity + ":back", back_label, (back_width, button_height),
                           unit=unit, icon=back_icon)
        imgui.set_cursor_screen_pos(origin)
        imgui.dummy((max(1., width), total_height))
        return ComposerTopClicks(back, changed)

    def _toggle_size(self, label: str, unit: float) -> Point:
        """Measure a themed checkbox: square frame, inner spacing and label."""
        style = imgui.get_style()
        text_width, text_height = self._measure(label, 12 * unit)
        frame = text_height + 2 * style.frame_padding[1]
        return frame + style.item_inner_spacing[0] + text_width, frame

    def _toggle(self, toggle: MailToggle, position: Point, unit: float, enabled: bool) -> bool:
        imgui.set_cursor_screen_pos(position)
        imgui.push_font(self._font(), 12 * unit * self.font_scale)
        imgui.begin_disabled(not enabled)
        try:
            changed, _value = CustomWidgets.bool_toggle(toggle.label + "##" + toggle.identity,
                                                        toggle.value, sound_key="switch")
        finally:
            imgui.end_disabled()
            imgui.pop_font()
        self.regions[toggle.identity] = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
        return bool(changed and enabled)

    def composer_status_row(self, status: str, count: str, width: float, *, unit: float = 1.,
                            success: bool = False) -> None:
        """Draw the post-editor status and the editor's character counter."""
        colors = mail_colors()
        origin = tuple(imgui.get_cursor_screen_pos())
        height = max(26 * unit, self._measure(status, 11 * unit)[1],
                     self._measure(count, 11 * unit)[1])
        self.regions["composer:status"] = origin, (origin[0] + width, origin[1] + height)
        self._label(status, origin, (origin[0] + width * .72, origin[1] + height),
                    11 * unit, colors.feedback if success else colors.muted, align=(0., .5))
        self._label(count, (origin[0] + width * .72, origin[1]),
                    (origin[0] + width, origin[1] + height), 11 * unit, colors.muted,
                    align=(1., .5))
        imgui.set_cursor_screen_pos(origin)
        imgui.dummy((max(1., width), height))

    def composer_tool_row(self, identity: str, tools: tuple[MailChoice, ...], width: float, *,
                          unit: float = 1., toggle: MailToggle | None = None,
                          enabled: bool = True) -> ComposerToolClicks:
        """Draw the optional toggle on the left and the tools right-aligned above the editor.

        When the toggle and tools do not share one row the toggle keeps its own
        row and the tools move below it, shrinking only if they still overflow.
        Tool keys are their button identities; ``identity`` names the row region.
        """
        origin = tuple(imgui.get_cursor_screen_pos())
        gap, row_gap = 7 * unit, 6 * unit
        height = self.button_height(unit=unit)
        tool_widths = tuple(self.button_width(tool.label, unit=unit, icon=tool.icon) for tool in tools)
        tools_span = sum(tool_widths) + gap * max(0, len(tools) - 1)
        if tools_span > width:
            scale = max(1., width - gap * max(0, len(tools) - 1)) / max(1., sum(tool_widths))
            tool_widths = tuple(max(1., tool_width * scale) for tool_width in tool_widths)
            tools_span = sum(tool_widths) + gap * max(0, len(tools) - 1)
        toggle_width = self._toggle_size(toggle.label, unit)[0] if toggle is not None else 0.
        split = toggle is not None and bool(tools) and toggle_width + gap + tools_span > width
        rows = 2 if split else 1
        total = rows * height + (rows - 1) * row_gap if toggle is not None or tools else 0.
        toggle_clicked = False
        if toggle is not None:
            toggle_height = self._toggle_size(toggle.label, unit)[1]
            toggle_clicked = self._toggle(toggle, (origin[0], origin[1] + (height - toggle_height) * .5),
                                          unit, enabled)
        tools_y = origin[1] + (height + row_gap if split else 0.)
        x = origin[0] + max(0., width - tools_span)
        tool_clicked = ""
        for tool, tool_width in zip(tools, tool_widths):
            imgui.set_cursor_screen_pos((x, tools_y))
            if self.button(tool.key, tool.label, (tool_width, height), unit=unit, icon=tool.icon,
                           enabled=enabled):
                tool_clicked = tool.key
            x += tool_width + gap
        self.regions[identity] = origin, (origin[0] + width, origin[1] + total)
        imgui.set_cursor_screen_pos(origin)
        imgui.dummy((max(1., width), max(1., total)))
        return ComposerToolClicks(tool_clicked, toggle_clicked)

    def _send_row_layout(self, label: str, helper: str, width: float, *, icon: str, unit: float,
                         attach: MailAttach | None, tools: tuple[MailChoice, ...],
                         toggle: MailToggle | None) -> _SendRowLayout:
        """Place tools beside submit when they fit, else on rows above it."""
        gap = 7 * unit
        send_width = min(width * .6, max(100 * unit, self.button_width(label, unit=unit, icon=icon)))
        send_span = send_width + self.attach_span(attach, unit=unit)
        tool_widths = tuple(self.button_width(tool.label, unit=unit, icon=tool.icon) for tool in tools)
        toggle_width = self._toggle_size(toggle.label, unit)[0] if toggle is not None else 0.
        tools_span = sum(tool_widths) + gap * max(0, len(tools) - 1)
        group = tools_span + (toggle_width + (gap if tools else 0.) if toggle is not None else 0.)
        helper_room = min(160 * unit, self._measure(helper, 11 * unit)[0]) + 8 * unit if helper else 0.
        if not group or group + gap + send_span + helper_room <= width:
            rows = 1
        elif group <= width:
            rows = 2
        else:
            rows = 3 if toggle is not None and tools else 2
            if tools_span > width:
                room = max(1., width - gap * max(0, len(tools) - 1))
                scale = room / max(1., sum(tool_widths))
                tool_widths = tuple(max(1., tool_width * scale) for tool_width in tool_widths)
        height = 13 * unit + rows * self.button_height(unit=unit) + (rows - 1) * 6 * unit
        return _SendRowLayout(rows, send_width, tool_widths, toggle_width, height)

    def composer_send_row_height(self, label: str, helper: str, width: float, *, icon: str,
                                 unit: float = 1., attach: MailAttach | None = None,
                                 tools: tuple[MailChoice, ...] = (),
                                 toggle: MailToggle | None = None) -> float:
        """Height ``composer_send_row`` reserves for the same inputs."""
        return self._send_row_layout(label, helper, width, icon=icon, unit=unit, attach=attach,
                                     tools=tools, toggle=toggle).height

    def composer_send_row(self, identity: str, label: str, helper: str, width: float,
                          *, icon: str, unit: float = 1., enabled: bool = True,
                          attach: MailAttach | None = None, tools: tuple[MailChoice, ...] = (),
                          toggle: MailToggle | None = None,
                          tools_enabled: bool = True) -> MailSendClicks:
        """Draw the divider, the toggle and tools on the left, attach and submit on the right.

        Tool keys are their button identities; the clicked key is reported in
        ``MailSendClicks.tool``.  Narrow rows move the toggle and tools to a
        left-aligned row above submit, splitting the toggle onto its own row
        before shrinking tools.  The helper fills the gap left of the actions.
        """
        colors = mail_colors()
        origin = tuple(imgui.get_cursor_screen_pos())
        layout = self._send_row_layout(label, helper, width, icon=icon, unit=unit, attach=attach,
                                       tools=tools, toggle=toggle)
        height = self.button_height(unit=unit)
        gap, row_gap = 7 * unit, 6 * unit
        right = origin[0] + width
        actions_width = layout.send_width + self.attach_span(attach, unit=unit)
        divider_y = origin[1] + 1 * unit
        imgui.get_window_draw_list().add_line((origin[0], divider_y), (right, divider_y),
                                               imgui.get_color_u32(colors.border), thickness=unit)
        top_y = origin[1] + 13 * unit
        send_y = top_y + (layout.rows - 1) * (height + row_gap)
        tools_y = send_y if layout.rows == 1 else send_y - height - row_gap
        x = origin[0]
        toggle_clicked = False
        if toggle is not None:
            toggle_height = self._toggle_size(toggle.label, unit)[1]
            toggle_y = top_y if layout.rows == 3 else tools_y
            toggle_clicked = self._toggle(toggle, (x, toggle_y + (height - toggle_height) * .5),
                                          unit, tools_enabled)
            if layout.rows != 3:
                x += layout.toggle_width + gap
        tool_clicked = ""
        for tool, tool_width in zip(tools, layout.tool_widths):
            imgui.set_cursor_screen_pos((x, tools_y))
            if self.button(tool.key, tool.label, (tool_width, height), unit=unit, icon=tool.icon,
                           enabled=tools_enabled):
                tool_clicked = tool.key
            x += tool_width + gap
        helper_start = x + unit if layout.rows == 1 and x > origin[0] else origin[0]
        helper_end = right - actions_width - 8 * unit
        if helper and helper_end > helper_start:
            self._label(helper, (helper_start, send_y), (helper_end, send_y + height), 11 * unit,
                        colors.muted, align=(1., .5))
        imgui.set_cursor_screen_pos((origin[0] + max(0., width - actions_width), send_y))
        clicks = self.send_actions(identity, label, layout.send_width, icon=icon, unit=unit,
                                   enabled=enabled, attach=attach)
        imgui.set_cursor_screen_pos(origin)
        imgui.dummy((max(1., width), layout.height))
        return MailSendClicks(clicks.send, clicks.attach, tool_clicked, toggle_clicked)

    def attach_span(self, attach: MailAttach | None, *, unit: float = 1.) -> float:
        """Width the optional square attach icon and its gap add before a send button."""
        return self.button_height(unit=unit) + 6 * unit if attach is not None else 0.

    def send_actions(self, identity: str, label: str, button_width: float, *, icon: str,
                     unit: float = 1., enabled: bool = True,
                     attach: MailAttach | None = None) -> MailSendClicks:
        """Draw an optional square attach icon, then the send button, from the cursor.

        The attach icon keeps the send height so the pair reads as one action
        group; its full label lives in a Hover that also explains why it is
        disabled.  Reserves ``attach_span + button_width`` horizontally.
        """
        origin = tuple(imgui.get_cursor_screen_pos())
        height = self.button_height(unit=unit)
        attached = False
        if attach is not None:
            attached = self.button(attach.identity, "", (height, height), unit=unit,
                                   icon=attach.icon, enabled=attach.enabled)
            if imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
                request_item_tooltip(attach.tooltip)
        imgui.set_cursor_screen_pos((origin[0] + self.attach_span(attach, unit=unit), origin[1]))
        sent = self.button(identity, label, (max(1., button_width), height), unit=unit,
                           kind="send", icon=icon, enabled=enabled)
        return MailSendClicks(sent, attached)

    def _label(self, label: str, lo: Point, hi: Point, size: float, color: Color,
               *, strong: bool = False, align: Point = (.5, .5)) -> bool:
        imgui.push_font(self._font(strong), size * self.font_scale)
        try:
            return bool(draw_ellipsized_text(imgui.get_window_draw_list(), lo, hi, label, color, align))
        finally:
            imgui.pop_font()

    def _wrapped(self, text: str, lo: Point, width: float, size: float, color: Color,
                 *, strong: bool = False) -> None:
        font = self._font(strong)
        imgui.push_font(font, size * self.font_scale)
        try:
            font_size = imgui.get_font_size()
            imgui.get_window_draw_list().add_text(
                lo, imgui.get_color_u32(color), text, font=font,
                font_size=font_size, wrap_width=max(1., width))
        finally:
            imgui.pop_font()

    def button(self, identity: str, label: str, size: Point, *, unit: float = 1.,
               kind: MailButtonKind = "action", selected: bool = False,
               enabled: bool = True, icon: str = "", count: int | None = None,
               compact: bool = False) -> bool:
        colors = mail_colors()
        imgui.begin_disabled(not enabled)
        try:
            clicked = CustomWidgets.invisible_button(identity, (max(1., size[0]), max(1., size[1])),
                                                       sound_key="switch", flags=imgui.ButtonFlags.ENABLE_NAV)
            lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
            self.regions[identity] = lo, hi
            hovered = imgui.is_item_hovered() and enabled
            pressed = imgui.is_item_active() and enabled
            focused = imgui.is_item_focused() and enabled
            emphasis = kind in {"feedback", "send"} or kind == "choice" and selected
            if kind == "feedback":
                fill = colors.feedback_pressed if pressed else colors.feedback_hovered if hovered else colors.feedback
                edge = colors.feedback_border
            elif kind == "send":
                fill = colors.send_pressed if pressed else colors.send_hovered if hovered else colors.send
                edge = colors.send_border
            elif kind == "choice" and selected:
                fill = colors.selection_pressed if pressed else colors.selection_hovered if hovered else colors.selection
                edge = colors.selection_border
            else:
                fill = colors.pressed if pressed else colors.hovered if hovered else colors.card
                edge = colors.border
            ink = colors.on_emphasis if emphasis else colors.text
            if not enabled:
                fill, edge, ink = colors.card, colors.border, colors.disabled
            draw_settings_surface(imgui.get_window_draw_list(), lo, hi, radius=9 * unit,
                                  fill=fill, edge=colors.selection_border if focused else edge,
                                  thickness=(2 if focused else 0 if colors.flat_buttons else 1) * unit, target="controls")
            if colors.flat_buttons and enabled and kind in {"feedback", "send"}:
                draw_settings_selection_rim(imgui.get_window_draw_list(), lo, hi, radius=9 * unit,
                                            inset=2 * unit, thickness=unit)
            icon_ink = ink if emphasis or not enabled else colors.muted
            if icon and not label and count is None and kind != "choice":
                draw_centered_icon(imgui.get_window_draw_list(), lo, hi, icon,
                                   (18 * unit, 18 * unit), icon_ink)
                return bool(clicked and enabled)
            padding = (6 if compact else 10) * unit
            usable = max(1., hi[0] - lo[0] - 2 * padding)
            label_size = (11 if compact else 12) * unit
            label_width = self._measure(label, label_size, strong=True)[0]
            icon_width = 24 * unit if icon else 0.
            badge_width = (max(18 * unit, self._measure(str(max(0, count)), 11 * unit)[0] + 8 * unit)
                           if count is not None else 0.)
            after = badge_width + 6 * unit if count is not None else 0.
            drawn_label_width = max(1., min(label_width, usable - icon_width - after))
            content_width = min(usable, drawn_label_width + icon_width + after)
            x = lo[0] + padding + max(0., (usable - content_width) * .5)
            dl = imgui.get_window_draw_list()
            if icon:
                draw_centered_icon(dl, (x, lo[1]), (x + 18 * unit, hi[1]), icon,
                                   (18 * unit, 18 * unit), icon_ink)
                x += icon_width
            clipped = self._label(label, (x, lo[1]), (x + drawn_label_width, hi[1]), label_size,
                                  ink, strong=True)
            if count is not None:
                badge_left = min(hi[0] - padding - badge_width, x + drawn_label_width + 6 * unit)
                badge_height = min(hi[1] - lo[1] - 8 * unit, max(18 * unit, 14 * unit * self.font_scale))
                badge_lo = badge_left, (lo[1] + hi[1] - badge_height) * .5
                badge_hi = badge_left + badge_width, badge_lo[1] + badge_height
                draw_settings_surface(dl, badge_lo, badge_hi, radius=5 * unit,
                                      fill=colors.badge, edge=colors.border, thickness=0., target="controls")
                self._label(str(max(0, count)), badge_lo, badge_hi, 11 * unit, ink)
            if hovered and clipped:
                request_item_tooltip(label)
            return bool(clicked and enabled)
        finally:
            imgui.end_disabled()

    def segments(self, identity: str, choices: tuple[MailChoice, ...], selected: str,
                 width: float, *, unit: float = 1., enabled: bool = True) -> str | None:
        """Reserve a compact equal-width group, wrapping whole controls if needed."""
        if not choices:
            return None
        colors = mail_colors()
        padding, gap = 5 * unit, 3 * unit
        height = self.button_height(unit=unit, compact=True)
        inner = max(1., width - 2 * padding)
        cell = max(1., (inner - gap * (len(choices) - 1)) / len(choices))
        stacked = any(self.button_width(choice.label, unit=unit, kind="choice", compact=True,
                                        count=choice.count, icon=choice.icon) > cell
                      for choice in choices)
        total_height = 2 * padding + (height * len(choices) + gap * (len(choices) - 1) if stacked else height)
        lo = tuple(imgui.get_cursor_screen_pos())
        hi = lo[0] + max(1., width), lo[1] + total_height
        draw_settings_surface(imgui.get_window_draw_list(), lo, hi, radius=12 * unit,
                              fill=colors.panel, edge=colors.border, thickness=unit, target="controls")
        self.regions[identity] = lo, hi
        changed = None
        for index, choice in enumerate(choices):
            x = lo[0] + padding + (0. if stacked else index * (cell + gap))
            y = lo[1] + padding + (index * (height + gap) if stacked else 0.)
            imgui.set_cursor_screen_pos((x, y))
            key = identity + ":" + choice.key
            if self.button(key, choice.label, (inner if stacked else cell, height), unit=unit,
                           kind="choice", selected=choice.key == selected, enabled=enabled,
                           compact=True, count=choice.count, icon=choice.icon):
                changed = choice.key
            self.regions[choice.key] = self.regions[key]
        imgui.set_cursor_screen_pos(lo)
        imgui.dummy((max(1., width), total_height))
        return changed

    def categories(self, identity: str, categories: tuple[MailCategory, ...], selected: str,
                   width: float, *, unit: float = 1., enabled: bool = True) -> str | None:
        """Draw three roomy cards or readable icon/title/description rows."""
        if not categories:
            return None
        colors = mail_colors()
        gap, padding = 8 * unit, 12 * unit
        cell = max(1., (width - (len(categories) - 1) * gap) / len(categories))
        min_cell = max(130 * unit, max(self._measure(category.label, 14 * unit, strong=True)[0]
                                       for category in categories) + 2 * padding)
        stacked = cell < min_cell
        cell = max(1., width) if stacked else cell
        text_width = max(1., cell - (56 if stacked else 24) * unit)
        title_height = max(self._measure(category.label, 14 * unit, strong=True, width=text_width)[1]
                           for category in categories)
        description_height = max(self._measure(category.description, 11 * unit, width=text_width)[1]
                                 for category in categories)
        height = max((58 if stacked else 105) * unit,
                     2 * padding + title_height + description_height + (4 if stacked else 34) * unit)
        lo = tuple(imgui.get_cursor_screen_pos())
        total_height = height * len(categories) + gap * (len(categories) - 1) if stacked else height
        self.regions[identity] = lo, (lo[0] + width, lo[1] + total_height)
        changed = None
        imgui.begin_disabled(not enabled)
        try:
            for index, category in enumerate(categories):
                start = lo[0] + (0. if stacked else index * (cell + gap)), lo[1] + (index * (height + gap) if stacked else 0.)
                imgui.set_cursor_screen_pos(start)
                key = identity + ":" + category.key
                clicked = CustomWidgets.invisible_button(key, (cell, height), sound_key="switch",
                                                         flags=imgui.ButtonFlags.ENABLE_NAV)
                end = start[0] + cell, start[1] + height
                self.regions[category.key] = self.regions[key] = start, end
                active = selected == category.key
                hovered = imgui.is_item_hovered() and enabled
                pressed = imgui.is_item_active() and enabled
                focused = imgui.is_item_focused() and enabled
                fill = ((colors.selection_pressed if pressed else colors.selection_hovered if hovered else colors.selection)
                        if active else (colors.pressed if pressed else colors.hovered if hovered else colors.card))
                ink = colors.on_emphasis if active else colors.text
                secondary = colors.on_emphasis if active else colors.muted
                if not enabled:
                    fill, ink, secondary = colors.card, colors.disabled, colors.disabled
                dl = imgui.get_window_draw_list()
                draw_settings_surface(dl, start, end, radius=11 * unit, fill=fill,
                                      edge=colors.selection_border if (active or focused) and enabled else colors.border,
                                      thickness=(2 if focused else 0 if colors.flat_buttons else 1) * unit, target="controls")
                icon_lo = start[0] + padding, start[1] + padding
                icon_hi = icon_lo[0] + 22 * unit, end[1] - padding if stacked else icon_lo[1] + 22 * unit
                draw_centered_icon(dl, icon_lo, icon_hi, category.icon, (22 * unit, 22 * unit), secondary)
                text_x = start[0] + (44 * unit if stacked else padding)
                title_y = start[1] + padding if stacked else start[1] + padding + 30 * unit
                self._wrapped(category.label, (text_x, title_y), text_width, 14 * unit, ink, strong=True)
                self._wrapped(category.description, (text_x, title_y + title_height + 4 * unit),
                              text_width, 11 * unit, secondary)
                if clicked and enabled:
                    changed = category.key
        finally:
            imgui.end_disabled()
        imgui.set_cursor_screen_pos(lo)
        imgui.dummy((max(1., width), total_height))
        return changed
