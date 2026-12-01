"""Compact local-file cards with a native preview; draft mutations stay outside.

The fitted-media and enlarged-preview popup renderers are shared with received
mail attachments so drafts and thread thumbnails look and behave the same.
Ready images in the enlarged preview zoom and pan through the shared media
viewport. Owners draw the hovered card's media preview themselves (they own the
app), and an optional save action lives inside the enlarged preview.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import TYPE_CHECKING

from slimgui import imgui

from ....i18n import _T
from ..app.themes.mail import mail_colors
from ..control_glyphs import draw_control_glyph
from ..hover_media_types import HoverMedia
from ..material_symbols import material_icon
from ..media_viewport import MediaViewportState, draw_media_viewport
from ..paint import draw_centered_icon, draw_ellipsized_text
from ..settings_surfaces import draw_settings_surface
from ..texture import TexturePool
from ..tooltip import request_item_tooltip
from ..video_preview import VideoThumbnailCache
from ..widgets import CustomWidgets

if TYPE_CHECKING:
    from ..video_preview import VideoPlaybackPreview
    from .mail_controls import MailControls


@dataclass(frozen=True)
class AttachmentDraftItem:
    key: str
    label: str
    metadata: str
    media: HoverMedia


@dataclass(frozen=True)
class AttachmentHover:
    """A hovered thumbnail; the owner passes it to ``draw_media_hover`` anchored on this rect."""
    media: HoverMedia
    lo: tuple[float, float]
    hi: tuple[float, float]


@dataclass(frozen=True)
class AttachmentSave:
    """The owner's save action, shown beside Close inside the enlarged preview."""
    label: str
    enabled: bool = True
    status: str = ""


@dataclass(frozen=True)
class AttachmentPreviewResult:
    open: bool
    save: bool = False


Regions = dict[str, tuple[tuple[float, float], tuple[float, float]]]


def draw_attachment_media(media: HoverMedia, lo: tuple[float, float], hi: tuple[float, float], *,
                          unit: float, player: VideoPlaybackPreview | None = None) -> bool:
    """Fit an image/video frame into a rect, or a muted kind icon until it is ready."""
    visual = media.preview_path or (media.path if media.kind == "image" else "")
    texture_id = TexturePool.get_tex_id(visual) if visual else 0
    if media.kind == "video":
        texture_id = VideoThumbnailCache.get_tex_id(media.path, texture_id)
        if player is not None:
            player.mark_requested(media.path, muted=True)
            texture_id = player.get_tex_id(media.path, texture_id)
    texture = TexturePool.get_tex(texture_id) if texture_id else None
    ready = texture is not None and not TexturePool.is_placeholder_tex_id(texture_id)
    if ready:
        CustomWidgets.draw_fitted_image(imgui.get_window_draw_list(), texture_id, lo, hi,
                                       texture.width, texture.height, 6 * unit)
    else:
        icon = material_icon("video" if media.kind == "video" else "image" if visual else "copy")
        draw_centered_icon(imgui.get_window_draw_list(), lo, hi, icon, (28 * unit, 28 * unit), mail_colors().muted)
    return ready


def _zoomable_texture(media: HoverMedia) -> tuple[int, tuple[float, float]] | None:
    """A ready full-size image texture; None for videos and images still loading."""
    if media.kind != "image" or not media.path:
        return None
    texture_id = TexturePool.get_tex_id(media.path)
    texture = TexturePool.get_tex(texture_id) if texture_id else None
    if texture is None or TexturePool.is_placeholder_tex_id(texture_id) or not texture.width or not texture.height:
        return None
    return texture_id, (float(texture.width), float(texture.height))


def draw_attachment_preview_popup(popup_id: str, item: AttachmentDraftItem | None, controls: MailControls,
                                  regions: Regions, viewport: MediaViewportState, *, unit: float,
                                  save: AttachmentSave | None = None,
                                  player: VideoPlaybackPreview | None = None) -> AttachmentPreviewResult:
    """Draw the enlarged preview popup opened by the caller; ``open`` turns False once it is closed.

    Callers fit ``viewport`` whenever they open a different item.
    """
    screen_width, screen_height = imgui.get_io().display_size
    size = (min(1040 * unit, max(120., screen_width - 32 * unit)),
            min(820 * unit, max(180., screen_height - 32 * unit)))
    imgui.set_next_window_size(size, imgui.Cond.ALWAYS)
    imgui.set_next_window_pos((screen_width * .5, screen_height * .5), imgui.Cond.APPEARING, (.5, .5))
    colors = mail_colors()
    imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, 12 * unit)
    imgui.push_style_color(imgui.Col.POPUP_BG, colors.panel)
    imgui.push_style_color(imgui.Col.BORDER, colors.border)
    shown = imgui.begin_popup(popup_id, imgui.WindowFlags.NO_SAVED_SETTINGS)
    imgui.pop_style_color(2)
    imgui.pop_style_var()
    if not shown:
        return AttachmentPreviewResult(False)
    try:
        if item is None:
            imgui.close_current_popup()
            return AttachmentPreviewResult(False)
        position, extent = imgui.get_window_pos(), imgui.get_window_size()
        regions["attachment:preview"] = (position[0], position[1]), (position[0] + extent[0], position[1] + extent[1])
        zoomable = _zoomable_texture(item.media)
        imgui.text_wrapped(item.label)
        details = (item.metadata, save.status if save is not None else "",
                   _T("Scroll to zoom, drag to move, double-click to fit") if zoomable is not None else "")
        imgui.text_disabled("  ·  ".join(part for part in details if part))
        width = max(1., imgui.get_content_region_avail()[0])
        button_height = controls.button_height(unit=unit)
        height = max(1., imgui.get_content_region_avail()[1] - button_height - 16 * unit)
        lo = tuple(imgui.get_cursor_screen_pos())
        if zoomable is not None:
            draw_media_viewport("##AttachmentZoom", zoomable[0], zoomable[1], (width, height), viewport)
            ready = True
        else:
            imgui.dummy((width, height))
            ready = draw_attachment_media(item.media, lo, (lo[0] + width, lo[1] + height), unit=unit, player=player)
        if not ready:
            loading = item.media.kind == "image" and TexturePool.is_file_loading(item.media.path)
            status = _T("Loading preview..." if loading else "Preview unavailable for this file")
            draw_ellipsized_text(imgui.get_window_draw_list(), (lo[0], lo[1] + height - 32 * unit),
                                (lo[0] + width, lo[1] + height), status, mail_colors().muted, (.5, .5))
        gap = 8 * unit
        button_width = (width - gap) * .5 if save is not None else width
        saved = False
        if save is not None:
            saved = controls.button("attachment:preview:save", save.label, (button_width, button_height),
                                    unit=unit, enabled=save.enabled)
            regions["attachment:preview:save"] = controls.regions["attachment:preview:save"]
            imgui.same_line(spacing=gap)
        closed = controls.button("attachment:preview:close", _T("Close preview"), (button_width, button_height),
                                 unit=unit)
        regions["attachment:preview:close"] = controls.regions["attachment:preview:close"]
        if closed:
            imgui.close_current_popup()
        return AttachmentPreviewResult(not closed, saved)
    finally:
        imgui.end_popup()


class AttachmentDraftView:
    """Own only preview state and native geometry; return removed file keys."""

    def __init__(self) -> None:
        self.regions: Regions = {}
        self.hovered: AttachmentHover | None = None
        self._preview: str = ""
        self._identity: str = ""
        self._viewport = MediaViewportState()

    def reset(self) -> None:
        self._preview = ""
        self._identity = ""
        self.hovered = None
        self.regions.clear()

    @staticmethod
    def height(count: int, width: float, *, unit: float = 1.) -> float:
        columns = max(1, int((width + 8 * unit) / (120 * unit + 8 * unit)))
        return max(0., ceil(count / columns) * 116 * unit - 8 * unit) if count else 0.

    def draw(self, identity: str, items: tuple[AttachmentDraftItem, ...], controls: MailControls, *,
             width: float, unit: float = 1., enabled: bool = True,
             player: VideoPlaybackPreview | None = None) -> tuple[str, ...]:
        """Reserve wrapped cards; the caller may put them in a bounded child."""
        self.regions.clear()
        self.hovered = None
        if self._identity != identity:
            self._preview = ""
            self._identity = identity
        if not any(item.key == self._preview for item in items):
            self._preview = ""
        gap = 8 * unit
        width = max(1., width)
        columns = max(1, int((width + gap) / (120 * unit + gap)))
        card_width = (width - (columns - 1) * gap) / columns
        origin = tuple(imgui.get_cursor_screen_pos())
        removed: list[str] = []
        opened = ""
        colors = mail_colors()
        imgui.push_id(str(id(self)))
        imgui.begin_disabled(not enabled)
        try:
            imgui.push_id(identity)
            try:
                for index, item in enumerate(items):
                    lo = origin[0] + index % columns * (card_width + gap), origin[1] + index // columns * 116 * unit
                    hi = lo[0] + card_width, lo[1] + 108 * unit
                    if not imgui.is_rect_visible(lo, hi):
                        continue
                    imgui.push_id(item.key)
                    try:
                        imgui.set_cursor_screen_pos(lo)
                        imgui.set_next_item_allow_overlap()
                        clicked = imgui.invisible_button("##Preview", (card_width, 108 * unit))
                        hovered = imgui.is_item_hovered()
                        self.regions["attachment:" + item.key + ":open"] = lo, hi
                        draw_settings_surface(imgui.get_window_draw_list(), lo, hi, radius=8 * unit,
                                              fill=colors.hovered if hovered else colors.card,
                                              edge=colors.border, thickness=unit)
                        draw_attachment_media(item.media, (lo[0] + 4 * unit, lo[1] + 4 * unit),
                                    (hi[0] - 4 * unit, lo[1] + 70 * unit), unit=unit)
                        imgui.push_font(controls.font or imgui.get_font(), 12 * unit * controls.font_scale)
                        try:
                            draw_ellipsized_text(imgui.get_window_draw_list(), (lo[0] + 6 * unit, lo[1] + 72 * unit),
                                                (hi[0] - 6 * unit, lo[1] + 88 * unit), item.label, colors.text)
                            draw_ellipsized_text(imgui.get_window_draw_list(), (lo[0] + 6 * unit, lo[1] + 90 * unit),
                                                (hi[0] - 6 * unit, hi[1] - 2 * unit), item.metadata, colors.muted)
                        finally:
                            imgui.pop_font()
                        if hovered:
                            self.hovered = AttachmentHover(item.media, lo, hi)
                        side = min(24 * unit, card_width)
                        close_lo = hi[0] - side, lo[1]
                        imgui.set_cursor_screen_pos(close_lo)
                        remove = imgui.invisible_button("##Remove", (side, side))
                        close_hi = tuple(imgui.get_item_rect_max())
                        self.regions["attachment:" + item.key + ":remove"] = close_lo, close_hi
                        draw_settings_surface(imgui.get_window_draw_list(), close_lo, close_hi, radius=6 * unit,
                                              fill=colors.pressed if imgui.is_item_active() else
                                              colors.hovered if imgui.is_item_hovered() else colors.panel,
                                              edge=colors.border, thickness=unit)
                        draw_control_glyph(imgui.get_window_draw_list(), "close", close_lo, close_hi, colors.text)
                        if imgui.is_item_hovered():
                            request_item_tooltip(_T("Remove attachment"))
                        if remove:
                            removed.append(item.key)
                        elif clicked:
                            opened = item.key
                    finally:
                        imgui.pop_id()
            finally:
                imgui.pop_id()
        finally:
            imgui.end_disabled()
        imgui.set_cursor_screen_pos(origin)
        imgui.dummy((width, self.height(len(items), width, unit=unit)))
        if opened:
            self._preview = opened
            self._viewport.fit()
            imgui.open_popup("##AttachmentPreview")
        preview = next((item for item in items if item.key == self._preview), None) if self._preview else None
        if not draw_attachment_preview_popup("##AttachmentPreview", preview, controls, self.regions, self._viewport,
                                             unit=unit, player=player).open:
            self._preview = ""
        imgui.pop_id()
        return tuple(removed)
