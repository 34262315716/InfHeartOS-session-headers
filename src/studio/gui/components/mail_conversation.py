"""Native, data-only mail conversation cards shared by inbox and gallery.

The owner supplies already localized labels and raw message bodies. Drawing
never acknowledges mail, changes a draft or performs a request. Height is the
caller's fixed viewport; long threads scroll inside that viewport, and a
floating Jump to latest pill overlays its bottom edge instead of shifting the
owner's layout. Image attachments with ready media show a thumbnail that reports
``hovered`` for the owner's media hover and opens the shared zoomable preview
popup, which carries the owner's save action; other files keep their actions on
the card.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from slimgui import imgui

from ....i18n import _T
from ..app.themes.mail import mail_colors
from ..hover_media_types import HoverMedia
from ..material_symbols import material_icon
from ..paint import draw_centered_icon
from ..settings_surfaces import draw_settings_selection_rim, draw_settings_surface
from ..media_viewport import MediaViewportState
from .attachment_draft import (AttachmentDraftItem, AttachmentHover, AttachmentSave, draw_attachment_media,
                               draw_attachment_preview_popup)

if TYPE_CHECKING:
    from .mail_controls import MailControls


@dataclass(frozen=True)
class MailAttachment:
    key: str
    label: str
    metadata: str
    open_label: str = ""
    save_label: str = ""
    status: str = ""
    busy: bool = False
    remove_label: str = ""
    media: HoverMedia | None = None
    preview_pending: bool = False

    @property
    def thumbnail(self) -> bool:
        return self.media is not None or self.preview_pending


@dataclass(frozen=True)
class MailAttachmentAction:
    key: str
    kind: Literal["open", "save", "remove"]


@dataclass(frozen=True)
class MailThreadMessage:
    key: str
    sender: str
    timestamp: str
    body: str
    own: bool = False
    attachments: tuple[MailAttachment, ...] = ()


@dataclass(frozen=True)
class MailThreadSpec:
    subject: str
    status: str
    metadata: str
    messages: tuple[MailThreadMessage, ...]
    empty_message: str = ""


class MailConversation:
    """A fixed-height native reader; its stable child ID owns scroll position."""

    def __init__(self) -> None:
        self.font: imgui.Font | None = None
        self.strong_font: imgui.Font | None = None
        self.font_scale = 1.0
        self.controls: MailControls | None = None
        self.attachment_actions: tuple[MailAttachmentAction, ...] = ()
        self.attachment_regions: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
        self._measurements: dict[tuple[str, float, float, bool], float] = {}
        self._fonts: tuple[imgui.Font | None, imgui.Font | None] = (None, None)
        self._native_font_scale: tuple[float, float] = (0., 0.)
        self.regions: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
        self.latest_region: tuple[tuple[float, float], tuple[float, float]] | None = None
        self.visible_message_keys: tuple[str, ...] = ()
        self.at_latest = False
        self.has_new_messages = False
        self._identity = ""
        self._message_keys: tuple[str, ...] = ()
        self._jump_pending = False
        self._jump_frames = 0
        self._last_size: tuple[float, float] = (0., 0.)
        self._last_text_scale: tuple[float, float, float] = (0., 0., 0.)
        self.hovered: AttachmentHover | None = None
        self._preview = ""
        self._opened = ""
        self._viewport = MediaViewportState()

    def jump_to_latest(self) -> None:
        """Scroll on the next native layout; do not claim offscreen letters read."""
        self._jump_pending = True
        self._jump_frames = 2

    def _height(self, text: str, width: float, size: float, strong: bool = False) -> float:
        fonts = self.font, self.strong_font
        style = imgui.get_style()
        native_scale = style.font_scale_main, style.font_scale_dpi
        if (self._fonts[0] is not fonts[0] or self._fonts[1] is not fonts[1]
                or self._native_font_scale != native_scale):
            self._fonts = fonts
            self._native_font_scale = native_scale
            self._measurements.clear()
        font = (self.strong_font or self.font) if strong else self.font
        key = text, max(1., width), size * self.font_scale, strong
        result = self._measurements.get(key)
        if result is None:
            imgui.push_font(font or imgui.get_font(), key[2])
            try:
                result = imgui.calc_text_size(text or " ", wrap_width=key[1])[1]
            finally:
                imgui.pop_font()
            if len(self._measurements) > 256:
                self._measurements.clear()
            self._measurements[key] = result
        return result

    def _text(self, text: str, width: float, size: float,
              color: tuple[float, float, float, float], *, strong: bool = False) -> None:
        font = (self.strong_font or self.font) if strong else self.font
        imgui.push_font(font or imgui.get_font(), size * self.font_scale)
        imgui.push_style_color(imgui.Col.TEXT, color)
        imgui.push_text_wrap_pos(imgui.get_cursor_pos()[0] + max(1., width))
        try:
            imgui.text_wrapped(text)
        finally:
            imgui.pop_text_wrap_pos()
            imgui.pop_style_color()
            imgui.pop_font()

    def draw(self, identity: str, spec: MailThreadSpec, size: tuple[float, float], *,
             unit: float = 1.0, reset_scroll: bool = False) -> None:
        """Reserve ``size`` and draw a wrapped header plus sender-separated letters."""
        self.regions.clear()
        self.attachment_regions.clear()
        self.attachment_actions = ()
        self.hovered = None
        self.latest_region = None
        self.visible_message_keys = ()
        keys = tuple(message.key for message in spec.messages)
        changed_thread = self._identity != identity or reset_scroll
        added_messages = bool(set(keys) - set(self._message_keys))
        following = self.at_latest
        style = imgui.get_style()
        text_scale = self.font_scale, style.font_scale_main, style.font_scale_dpi
        if changed_thread:
            self._preview = ""
            self.has_new_messages = False
            self.jump_to_latest()
        elif added_messages:
            if following:
                self.jump_to_latest()
            else:
                self.has_new_messages = True
        elif following and (size != self._last_size or text_scale != self._last_text_scale):
            self.jump_to_latest()
        self._identity = identity
        self._message_keys = keys
        self._last_size = size
        self._last_text_scale = text_scale
        colors = mail_colors()
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0., 0.))
        shown = imgui.begin_child(identity, size, imgui.ChildFlags.ALWAYS_USE_WINDOW_PADDING,
                                 imgui.WindowFlags.NO_BACKGROUND)
        try:
            if not shown:
                return
            visible: list[str] = []
            width = max(1., imgui.get_content_region_avail()[0])
            if spec.subject:
                self._text(spec.subject, width, 19 * unit, colors.text, strong=True)
            if spec.status or spec.metadata:
                self._text(spec.status + (" · " + spec.metadata if spec.metadata else ""),
                           width, 11 * unit, colors.muted)
            if spec.subject or spec.status or spec.metadata:
                imgui.dummy((0., 4 * unit))
            if not spec.messages:
                self._text(spec.empty_message, width, 12 * unit, colors.muted)
            for message in spec.messages:
                start = tuple(imgui.get_cursor_screen_pos())
                padding = 10 * unit
                inner = max(1., width - 2 * padding)
                meta = message.sender + (" · " + message.timestamp if message.timestamp else "")
                meta_height = self._height(meta, inner, 11 * unit, True)
                body_height = self._height(message.body, inner, 12 * unit) if message.body else 0.
                height = meta_height + body_height + 2 * padding + 6 * unit
                height += sum(self._attachment_height(item, inner, unit) for item in message.attachments)
                end = start[0] + width, start[1] + height
                self.regions[message.key] = start, end
                if imgui.is_rect_visible(start, end):
                    visible.append(message.key)
                draw_settings_surface(imgui.get_window_draw_list(), start, end, radius=8 * unit,
                                      fill=colors.card, edge=colors.border, thickness=unit)
                imgui.set_cursor_screen_pos((start[0] + padding, start[1] + padding))
                self._text(meta, inner, 11 * unit,
                           colors.muted if message.own else colors.selection, strong=True)
                imgui.set_cursor_screen_pos((start[0] + padding,
                                             start[1] + padding + meta_height + 6 * unit))
                if message.body:
                    self._text(message.body, inner, 12 * unit, colors.text)
                file_y = start[1] + padding + meta_height + 6 * unit + body_height
                for attachment in message.attachments:
                    imgui.set_cursor_screen_pos((start[0] + padding, file_y))
                    self._attachment(attachment, inner, unit)
                    file_y += self._attachment_height(attachment, inner, unit)
                imgui.set_cursor_screen_pos((start[0], end[1]))
                imgui.dummy((width, 6 * unit))
            # Scroll targets are resolved at the next BeginChild. Comparing
            # actual final geometry avoids declaring the first, top frame read
            # because ImGui still reports the previous frame's scroll maximum.
            bottom = imgui.get_window_pos()[1] + imgui.get_window_size()[1]
            last_bottom = next(reversed(self.regions.values()))[1][1] if self.regions else bottom
            self.at_latest = last_bottom <= bottom + 2 * unit
            if self._jump_pending:
                if self._jump_frames > 0 or not self.at_latest:
                    imgui.set_scroll_y(1e12)
                    self._jump_frames = max(0, self._jump_frames - 1)
                else:
                    self._jump_pending = False
            if self.at_latest:
                self.has_new_messages = False
            elif not self._jump_pending:
                self._draw_latest(unit)
            self._draw_preview(spec, unit)
            if not self._jump_pending and not imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP):
                self.visible_message_keys = tuple(visible)
        finally:
            imgui.end_child()
            imgui.pop_style_var()

    def _draw_latest(self, unit: float) -> None:
        """Float the jump pill over the viewport bottom.

        It is its own child window so letters and thumbnails underneath are not
        hovered or clicked through it, and the owner's layout never moves.
        """
        colors = mail_colors()
        label = _T("New reply · Jump to latest" if self.has_new_messages else "Jump to latest")
        imgui.push_font((self.strong_font or self.font) or imgui.get_font(), 11 * unit * self.font_scale)
        try:
            text = imgui.calc_text_size(label)
            size = text[0] + 28 * unit, max(26 * unit, text[1] + 10 * unit)
            window_pos, window_size = imgui.get_window_pos(), imgui.get_window_size()
            lo = (window_pos[0] + max(0., (window_size[0] - size[0]) * .5),
                  window_pos[1] + window_size[1] - size[1] - 10 * unit)
            hi = lo[0] + size[0], lo[1] + size[1]
            imgui.set_cursor_screen_pos(lo)
            imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0., 0.))
            shown = imgui.begin_child("##MailLatest", size, imgui.ChildFlags.NONE,
                                     imgui.WindowFlags.NO_BACKGROUND | imgui.WindowFlags.NO_SCROLLBAR |
                                     imgui.WindowFlags.NO_SCROLL_WITH_MOUSE)
            try:
                if not shown:
                    return
                clicked = imgui.invisible_button("##JumpToLatest", size)
                hovered, active = imgui.is_item_hovered(), imgui.is_item_active()
                fill = colors.send_pressed if active else colors.send_hovered if hovered else colors.send
                dl = imgui.get_window_draw_list()
                draw_settings_surface(dl, lo, hi, radius=size[1] * .5, fill=fill, edge=colors.send_border,
                                      thickness=0 if colors.flat_buttons else unit, target="controls")
                if colors.flat_buttons:
                    draw_settings_selection_rim(dl, lo, hi, radius=size[1] * .5,
                                                inset=2 * unit, thickness=unit)
                dl.add_text((lo[0] + (size[0] - text[0]) * .5, lo[1] + (size[1] - text[1]) * .5),
                            imgui.get_color_u32(colors.on_emphasis), label)
            finally:
                imgui.end_child()
                imgui.pop_style_var()
        finally:
            imgui.pop_font()
        self.latest_region = lo, hi
        if clicked:
            self.jump_to_latest()

    def _draw_preview(self, spec: MailThreadSpec, unit: float) -> None:
        controls = self.controls
        if self._opened:
            self._preview, self._opened = self._opened, ""
            self._viewport.fit()
            imgui.open_popup("##MailAttachmentPreview")
        if not self._preview or controls is None:
            return
        found = next((attachment for message in spec.messages for attachment in message.attachments
                      if attachment.key == self._preview and attachment.media is not None), None)
        item = (AttachmentDraftItem(found.key, found.label, found.metadata, found.media)
                if found is not None and found.media is not None else None)
        save = (AttachmentSave(found.save_label, not found.busy, found.status)
                if found is not None and found.save_label else None)
        result = draw_attachment_preview_popup("##MailAttachmentPreview", item, controls, self.attachment_regions,
                                               self._viewport, unit=unit, save=save)
        if result.save and found is not None:
            self.attachment_actions += (MailAttachmentAction(found.key, "save"),)
        if not result.open:
            self._preview = ""

    @staticmethod
    def _thumbnail_size(width: float, unit: float) -> tuple[float, float]:
        return min(width, 240 * unit), 150 * unit

    def _thumbnail(self, attachment: MailAttachment, lo: tuple[float, float], width: float, unit: float) -> None:
        """Draw a clickable fitted image, or a reserved placeholder while it downloads."""
        colors = mail_colors()
        size = self._thumbnail_size(width, unit)
        hi = lo[0] + size[0], lo[1] + size[1]
        media = attachment.media
        hovered = False
        if media is not None:
            imgui.push_id(attachment.key)
            try:
                imgui.set_cursor_screen_pos(lo)
                if imgui.invisible_button("##Thumbnail", size):
                    self._opened = attachment.key
                hovered = imgui.is_item_hovered()
            finally:
                imgui.pop_id()
            self.attachment_regions["attachment:" + attachment.key + ":open"] = lo, hi
            if hovered:
                self.hovered = AttachmentHover(media, lo, hi)
        draw_settings_surface(imgui.get_window_draw_list(), lo, hi, radius=8 * unit,
                              fill=colors.hovered if hovered else colors.panel,
                              edge=colors.border, thickness=unit)
        inner = (lo[0] + 4 * unit, lo[1] + 4 * unit), (hi[0] - 4 * unit, hi[1] - 4 * unit)
        if media is not None:
            draw_attachment_media(media, *inner, unit=unit)
        else:
            draw_centered_icon(imgui.get_window_draw_list(), *inner, material_icon("image"),
                               (28 * unit, 28 * unit), colors.muted)

    def _attachment_height(self, attachment: MailAttachment, width: float, unit: float) -> float:
        height = self._height(attachment.label, width, 12 * unit, True)
        if attachment.thumbnail:
            height += self._thumbnail_size(width, unit)[1] + 6 * unit
        height += self._height(attachment.metadata, width, 11 * unit) + 12 * unit  # 8 above, 4 below
        if attachment.status:
            height += self._height(attachment.status, width, 11 * unit) + 4 * unit
        if self.controls is not None and self._actions(attachment):
            height += self.controls.button_height(unit=unit) + 4 * unit
        return height

    @staticmethod
    def _actions(attachment: MailAttachment) -> tuple[tuple[Literal["open", "save", "remove"], str], ...]:
        """Card buttons; a previewable image saves from its enlarged preview instead."""
        actions: tuple[tuple[Literal["open", "save", "remove"], str], ...] = (
            (("open", attachment.open_label),) if attachment.open_label else ())
        if attachment.save_label and attachment.media is None:
            actions += (("save", attachment.save_label),)
        if attachment.remove_label:
            actions += (("remove", attachment.remove_label),)
        return actions

    def _attachment(self, attachment: MailAttachment, width: float, unit: float) -> None:
        """Use the shared native actions; the feature owner executes returned events."""
        colors = mail_colors()
        origin = tuple(imgui.get_cursor_screen_pos())
        y = origin[1] + 8 * unit
        if attachment.thumbnail:
            self._thumbnail(attachment, (origin[0], y), width, unit)
            y += self._thumbnail_size(width, unit)[1] + 6 * unit
        imgui.set_cursor_screen_pos((origin[0], y))
        self._text(attachment.label, width, 12 * unit, colors.text, strong=True)
        y += self._height(attachment.label, width, 12 * unit, True)
        imgui.set_cursor_screen_pos((origin[0], y))
        self._text(attachment.metadata, width, 11 * unit, colors.muted)
        y += self._height(attachment.metadata, width, 11 * unit) + 4 * unit
        if attachment.status:
            imgui.set_cursor_screen_pos((origin[0], y))
            self._text(attachment.status, width, 11 * unit, colors.muted)
            y += self._height(attachment.status, width, 11 * unit) + 4 * unit
        controls = self.controls
        if controls is None:
            return
        actions = self._actions(attachment)
        if not actions:
            return
        button_width = max(1., (width - max(0, len(actions) - 1) * 6 * unit) / max(1, len(actions)))
        for index, (kind, label) in enumerate(actions):
            imgui.set_cursor_screen_pos((origin[0] + index * (button_width + 6 * unit), y))
            key = "attachment:" + attachment.key + ":" + kind
            if controls.button(key, label, (button_width, controls.button_height(unit=unit)),
                               unit=unit, enabled=not attachment.busy):
                self.attachment_actions += (MailAttachmentAction(attachment.key, kind),)
            self.attachment_regions[key] = controls.regions[key]
