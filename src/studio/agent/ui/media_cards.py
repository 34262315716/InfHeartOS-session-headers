"""Shared typed media cards for Genesis drafts, messages and tool outputs."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Callable, TYPE_CHECKING
import time

import bpy
from slimgui import imgui

from ...gui.tooltip import request_item_tooltip

from .media_card_layout import attachment_key, format_bytes, format_time, media_grid, media_preview_layout, select_media, waveform_display_levels
from .media_detail_layout import MediaDetailAction, MediaDetailLayout, media_detail_action_layout
from .chat_palette import chat_visuals
from .attachment_badge import draw_attachment_icon
from ...gui.number_shortcuts import NUMBER_SHORTCUT_COUNT
from .media_metadata import MediaMetadata, MediaMetadataCache
from .media_playback import MediaPlayback
from ..attachment_inputs import PendingAttachment, pending_attachment_payload, transcript_attachment_payload
from ..messages import display_reference_kind as classify_reference_attachment
from ..transcript import FileBlock, ImageBlock
from ...assets.service import AssetLibraryService
from ...gui.asset_drag import asset_drag_source, get_asset_drag
from ...gui.asset_drag_payload import AssetDragPayload, bundle_asset_payloads
from ...gui.scene_surfaces import draw_framed_surface, scene_button, scene_label, surface_visuals
from ...gui.panel_header import PanelHeaderState, draw_panel_header
from ...gui.paint import draw_centered_icon, draw_smooth_rect, draw_smooth_rect_filled
from ...gui.material_symbols import material_icon
from ...gui.app.themes import get_theme
from ...gui.display_scale import ui_unit
from ...gui import effects_policy
from ...gui.texture import TexturePool
from ...gui.video_preview import _create_frame_texture, _release_texture
from ...gui.widgets import CustomWidgets
from ....i18n import _T
from ....logger import logger

if TYPE_CHECKING:
    from ...panels.app import AIStudio


_KIND_LABELS = {"image": "Image", "video": "Video", "audio": "Audio", "model": "Model",
                "group": "Resource group", "directory": "Folder", "file": "File"}
_DETAIL_TITLES = {"image": "Image preview", "video": "Video preview", "audio": "Audio preview",
                  "model": "Model preview", "group": "Resource group", "directory": "Folder",
                  "file": "File preview"}
_DETAIL_ICONS = {"image": "generation/image", "video": "generation/video", "model": "generation/model",
                 "group": "navigation/workflows", "directory": "common/actions/folder"}
_VIDEO_HOVER_DELAY = .35
_VIDEO_HOVER_EXPIRY = .5


def _conversation_context_menu(owner):
    from ...context_menu import ContextMenuManager
    from ...context_menu.providers.base import MenuProvider
    from ...context_menu.core import MenuItem

    class ConversationAssetMenuProvider(MenuProvider):
        def get_menu_items(self, context, app):
            _owner, block, group = context
            path = Path(str(getattr(block, "path", "") or ""))
            exists = path.is_file()
            items = [
                MenuItem("save_as", "Save As", "context_menu/export", category="Basic", enabled=exists,
                         execute=lambda ctx, app: _owner._schedule_menu_action(app, "save_as", ctx[1])),
                MenuItem("copy", "Copy", "context_menu/clipboard", category="Basic", enabled=exists,
                         execute=lambda ctx, app: _owner._schedule_menu_action(app, "copy", ctx[1])),
                MenuItem("open", "Open", "common/actions/open_folder", category="Basic", enabled=exists,
                         execute=lambda ctx, app: _owner._schedule_menu_action(app, "open", ctx[1])),
                MenuItem("open_folder", "Open in Explorer", "common/actions/open_folder", category="Basic", enabled=exists,
                         execute=lambda ctx, app: _owner._schedule_menu_action(app, "open_folder", ctx[1])),
                MenuItem("details", "View Details", "common/status/info", category="Basic", enabled=True,
                         execute=lambda ctx, app: _owner._menu_details(ctx[1], ctx[2])),
            ]
            if not exists:
                for item in items[:-1]:
                    item.tooltips = [_T("Source file no longer exists")]
            return items

    return ContextMenuManager("##ConversationMediaContextMenu", ConversationAssetMenuProvider())


@lru_cache(maxsize=512)
def _path_kind(path):
    return classify_reference_attachment(path)


def _kind(block):
    if isinstance(block, PendingAttachment):
        return block.media_kind
    path = str(getattr(block, "path", ""))
    hint = getattr(block, "display_classification", ())
    if isinstance(hint, (tuple, list)) and len(hint) == 2 and hint[0] == path and hint[1]:
        return hint[1]
    return _path_kind(path)


def _detached_payload(payload: AssetDragPayload) -> AssetDragPayload:
    """Retain portable media, never source-file scene handles in a new file."""
    return replace(payload, scene_object="", scene_objects=(), model_structure="",
                   source_locations=[], local_reference={},
                   items=tuple(_detached_payload(item) for item in payload.items),
                   group_items=tuple(_detached_payload(item) for item in payload.group_items))


def _payload(block, source_list_id="", *, detach_scene: bool = False):
    if hasattr(block, "attachment_id"):
        payload = transcript_attachment_payload(block)
        if payload and source_list_id:
            payload = replace(payload, source_list_id=source_list_id)
    else:
        payload = pending_attachment_payload(block, source_list_id)
    return _detached_payload(payload) if payload and detach_scene else payload


def _as_file(block, **changes):
    if isinstance(block, FileBlock):
        return replace(block, **changes)
    values = {name: getattr(block, name) for name in FileBlock.__dataclass_fields__
              if name not in {"uid", "kind"} and hasattr(block, name)}
    values["attachment_id"] = attachment_key(block)
    values.update(changes)
    return FileBlock(**values)


def local_reference_input(block: PendingAttachment | FileBlock | ImageBlock) -> PendingAttachment:
    """Snapshot media metadata; the picker separately checks draft parent ownership."""
    if isinstance(block, PendingAttachment):
        return block
    fields = vars(block)
    values = {name: fields[name] for name in PendingAttachment.__dataclass_fields__
              if name in fields and name != "id"}
    values["id"] = block.attachment_id
    return PendingAttachment(**values)


class MediaCardsView:
    """Draw only visible cards; retain media identity through preview and reuse."""

    def __init__(self):
        self.metadata = MediaMetadataCache()
        self.player = MediaPlayback(silenced=effects_policy.media_muted)
        self._selection = {}
        self._anchors = {}
        self._textures = OrderedDict()
        self._player_tex = (None, None)
        self._player_revision = -1
        self._hover_player = None
        self._hover_tex = (None, None)
        self._hover_revision = -1
        self._hover_target = None
        self._hover_started = self._hover_seen = 0.0
        self._hover_frame = -1
        self._hover_timer_registered = False
        self._hover_timer = self._expire_hover
        self._detail = None
        self._detail_header_state = PanelHeaderState()
        self._detail_key = ""
        self._detail_selection_key = ""
        self._detail_seen = 0.0
        self._app = None
        self._save_busy = False
        self._epoch = 0
        self.control_rects = {}
        self.card_rects = {}
        self._identities = {}
        self._appearance = ""
        self.linked_highlight_id = ""
        self._compact_clip = None
        self._preview_sizes = OrderedDict()
        self._preview_layouts = OrderedDict()
        self._context_menu = None
        self._context_menu_group = ""
        self._pending_detail = None
        self._context_menu_seen = -1

    def measure(self, blocks, width, compact=False, *, allow_actions=True, appearance="", clear_action=False):
        values = tuple(block for block in blocks if getattr(block, "path", ""))
        if not compact and appearance in {"chat_white", "chat_blue"}:
            return self._preview_layout(values, width, appearance == "chat_blue").height
        height = imgui.get_text_line_height()
        action_height = max(32.0, height + 12.0) if appearance in {"chat_white", "chat_blue"} else 32.0
        return media_grid(len(values) + int(compact and clear_action), width, compact=compact, actions=allow_actions,
                          line_height=height, action_height=action_height,
                          preview_only=appearance in {"chat_white", "chat_blue"}).height

    def draw_hover(self, app, block):
        """Read-only mention hover shares the real cover, without starting playback."""
        metadata = self._metadata(block)
        imgui.begin_tooltip()
        try:
            width = max(100, min(480, app.screen_width * .5))
            imgui.push_text_wrap_pos(imgui.get_cursor_pos_x() + width)
            try:
                imgui.text_wrapped(str(getattr(block, "name", "") or Path(block.path).name))
                imgui.text(self._meta_text(block, metadata))
                if metadata.size_bytes:
                    imgui.text(format_bytes(metadata.size_bytes))
                if metadata.error:
                    imgui.text_wrapped(_T(metadata.error))
            finally:
                imgui.pop_text_wrap_pos()
            height = width * min(1.0, metadata.height / metadata.width) if metadata.width and metadata.height else width * .6
            lo = tuple(imgui.get_cursor_screen_pos())
            imgui.dummy((width, height))
            self._paint_preview(block, metadata, lo, (lo[0] + width, lo[1] + height))
        finally:
            imgui.end_tooltip()

    def close(self):
        self._epoch += 1
        self._stop_hover()
        self.player.close()
        self.metadata.close()
        for key, tex in self._textures.values():
            _release_texture(key, tex)
        self._textures.clear()
        _release_texture(*self._player_tex)
        self._player_tex = (None, None)
        self._player_revision = -1
        self._detail = None
        self._detail_selection_key = ""
        self._selection.clear()
        self._anchors.clear()
        self._identities.clear()
        self.control_rects.clear()
        self.card_rects.clear()
        self.linked_highlight_id = ""
        self._compact_clip = None
        self._preview_sizes.clear()
        self._preview_layouts.clear()
        if self._context_menu is not None:
            self._context_menu.dismiss()
        self._context_menu = None
        self._context_menu_group = ""
        self._pending_detail = None
        self._save_busy = False
        if self._app is not None and getattr(self._app, "_genesis_active_media", None) is self:
            self._app._genesis_active_media = None
        self._app = None

    # Context-menu actions -------------------------------------------------
    def finish_frame(self):
        """Discard action ownership when its source was removed or clipped."""
        if self._context_menu is not None and self._context_menu_seen != int(imgui.get_frame_count()):
            self._context_menu.dismiss()
            self._context_menu_group = ""
            self._pending_detail = None

    def _schedule_menu_action(self, app, action, block):
        # File dialogs and Blender clipboard operators need the writable
        # modal TIMER context, after ImGui's draw callback has returned.
        callback = getattr(self, "_menu_" + action)
        epoch = self._epoch
        def run(_context):
            if self._epoch == epoch and not app.is_closed():
                callback(block, app)
        app.schedule_action(run)

    def _menu_save_as(self, block, app):
        from shutil import copyfile
        from ...ops import FileCallbackRegistry
        path = Path(str(getattr(block, "path", "") or ""))
        if not path.is_file():
            app.push_error_message(_T("File not found. Export failed."))
            return
        ext = path.suffix or ".bin"

        def callback(target_path):
            try:
                if path.resolve() != Path(target_path).resolve():
                    copyfile(str(path), target_path)
                app.push_success_message(_T("Export completed"))
            except Exception:
                app.push_error_message(_T("File not found. Export failed."))

        callback_id = FileCallbackRegistry.register_callback(callback)
        if not callback_id:
            app.push_error_message(_T("The file picker is busy. Close it and try again."))
            return
        try:
            result = bpy.ops.bas.file_exporter("INVOKE_DEFAULT", callback_id=callback_id,
                                               filter_glob=f"*{ext}", filename_ext=ext,
                                               filepath=str(path))
            if not result or not ({"FINISHED", "RUNNING_MODAL"} & set(result)):
                FileCallbackRegistry.unregister_callback(callback_id)
                app.push_error_message(_T("File not found. Export failed."))
        except Exception:
            FileCallbackRegistry.unregister_callback(callback_id)
            app.push_error_message(_T("File not found. Export failed."))

    def _menu_copy(self, block, app):
        path = Path(str(getattr(block, "path", "") or ""))
        if not path.is_file():
            app.push_error_message(_T("Output file is missing or has been moved"))
            return
        try:
            if _kind(block) == "image":
                result = bpy.ops.bas.copy_image_to_clipboard_by_path(image_path=str(path))
            else:
                result = bpy.ops.bas.copy_media_file_to_clipboard(file_path=str(path))
            if result and "FINISHED" in result:
                app.push_success_message(_T("Image copied to clipboard" if _kind(block) == "image" else "File copied to clipboard"))
                return
        except Exception:
            logger.exception("Could not copy conversation resource: %s", path)
        try:
            bpy.context.window_manager.clipboard = str(path.resolve())
        except Exception:
            logger.exception("Could not copy fallback resource path: %s", path)
            app.push_error_message(_T("Copy to clipboard failed"))
        else:
            app.push_warning_message(_T("Could not copy the resource; its file path was copied instead"))

    def _menu_open(self, block, app):
        from ...panels.utils import open_path
        path = str(getattr(block, "path", "") or "")
        if not open_path(path):
            app.push_error_message(_T("Output file is missing or has been moved"))

    def _menu_open_folder(self, block, app):
        import platform
        import subprocess
        path = Path(str(getattr(block, "path", "") or ""))
        if not path.is_file():
            app.push_error_message(_T("Output file is missing or has been moved"))
            return
        path = path.resolve()
        system = platform.system()
        command = (["explorer", "/select,", str(path)] if system == "Windows" else
                   ["open", "-R", str(path)] if system == "Darwin" else
                   ["xdg-open", str(path.parent)])
        try:
            subprocess.Popen(command)
        except OSError:
            app.push_error_message(_T("Failed to open folder"))

    def _menu_details(self, block, group=""):
        # Open only after the context popup ends, at the card group's ID level.
        self._pending_detail = (block, str(group or "media"))

    def _stop_hover(self):
        """Cancel decoder work and release GPU state without touching explicit playback."""
        timers = getattr(bpy.app, "timers", None)
        if self._hover_timer_registered:
            self._hover_timer_registered = False
            if timers is not None and timers.is_registered(self._hover_timer):
                timers.unregister(self._hover_timer)
        player, self._hover_player = self._hover_player, None
        if player is not None:
            player.close()
        _release_texture(*self._hover_tex)
        self._hover_tex = (None, None)
        self._hover_revision = -1
        self._hover_target = None
        self._hover_started = self._hover_seen = 0.0
        self._hover_frame = -1
        if self._app is not None and getattr(self._app, "_genesis_hover_media", None) is self:
            self._app._genesis_hover_media = None

    def _explicit_media_active(self, app):
        owner = getattr(app, "_genesis_active_media", None)
        if self._detail is not None:
            return True
        if owner is None:
            owner = self
        player = getattr(owner, "player", None)
        return (getattr(owner, "_detail", None) is not None
                or bool(player and (player.playing or getattr(player, "loading", False))))

    def _expire_hover(self):
        # No ImGui calls here: the timer also handles a view hidden between draw
        # passes. MediaPlayback.close disposes its decoder on its worker pool.
        app = self._app
        if (self._hover_player is None or app is None
                or (callable(getattr(app, "is_closed", None)) and app.is_closed())
                or time.monotonic() - self._hover_seen > _VIDEO_HOVER_EXPIRY
                or self._explicit_media_active(app)
                or get_asset_drag(app).payload is not None):
            self._hover_timer_registered = False
            self._stop_hover()
            return None
        return .1

    def _video_hover(self, app, block, group, *, hovered, available=True):
        """A hover intention owns a separate decoder; explicit controls always win."""
        target = (group, attachment_key(block), str(block.path))
        if not hovered or not available or _kind(block) != "video":
            if self._hover_target == target:
                self._stop_hover()
            return
        blocked = (self._explicit_media_active(app)
                   or get_asset_drag(app).payload is not None
                   or imgui.is_mouse_down(imgui.MouseButton.LEFT))
        if blocked:
            self._stop_hover()
            return
        now = time.monotonic()
        if target != self._hover_target or now - self._hover_seen > _VIDEO_HOVER_EXPIRY:
            self._stop_hover()
            self._hover_target, self._hover_started = target, now
        self._hover_seen, self._hover_frame = now, imgui.get_frame_count()
        if now - self._hover_started < _VIDEO_HOVER_DELAY:
            return
        if self._hover_player is None:
            previous = getattr(app, "_genesis_hover_media", None)
            if previous is not None and previous is not self:
                previous._stop_hover()
            self._hover_player = MediaPlayback(silenced=effects_policy.media_muted)
            initial = getattr(block, "video_time", -1.0)
            self._hover_player.open(block.path, "video", binary=bpy.app.binary_path,
                                    position=initial if initial >= 0 else None)
            app._genesis_hover_media = self
            timers = getattr(bpy.app, "timers", None)
            if timers is not None and not self._hover_timer_registered:
                timers.register(self._hover_timer, first_interval=.1)
                self._hover_timer_registered = True
        self._hover_player.tick()

    def _label(self, dl, lo, hi, text, *, muted=False, center=False):
        visuals = self._visuals()
        if self._appearance:
            return self._chat_label(dl, lo, hi, str(text), visuals["muted" if muted else "text"],
                                    align=(.5 if center else 0, .5))
        return scene_label(dl, lo, hi, str(text), size=imgui.get_font_size(),
                           color=visuals["muted" if muted else "text"], align=(.5 if center else 0, .5))

    @staticmethod
    def _chat_label(dl, lo, hi, text, color, *, align=(0, .5)):
        """Measure and paint at the caller's effective size without rescaling it."""
        width = max(0.0, hi[0] - lo[0])
        if not text or not width:
            return False
        shown = str(text)
        truncated = imgui.calc_text_size(shown)[0] > width
        if truncated:
            left, right = 0, len(shown)
            while left < right:
                middle = (left + right + 1) // 2
                if imgui.calc_text_size(shown[:middle] + "…")[0] <= width:
                    left = middle
                else:
                    right = middle - 1
            shown = shown[:left] + "…"
        text_width, text_height = imgui.calc_text_size(shown)
        position = (lo[0] + (width - text_width) * align[0],
                    lo[1] + (hi[1] - lo[1] - text_height) * align[1])
        dl.push_clip_rect(lo, hi, True)
        try:
            dl.add_text(imgui.get_font(), imgui.get_font_size(), position, imgui.get_color_u32(color), shown)
        finally:
            dl.pop_clip_rect()
        return truncated

    def _visuals(self):
        if self._appearance:
            return chat_visuals()
        return surface_visuals()

    def _surface(self, dl, lo, hi, *, selected=False):
        if not self._appearance:
            return draw_framed_surface(dl, lo, hi, rounding=12, selected=selected)
        visuals = chat_visuals()
        theme = get_theme()
        if theme.radius.corner_style == "THEME":
            # Existing conversation cards used native circular corners.
            dl.add_rect_filled(lo, hi, imgui.get_color_u32(visuals["media"]), 12)
            dl.add_rect((lo[0] + 1, lo[1] + 1), (hi[0] - 1, hi[1] - 1),
                        imgui.get_color_u32(visuals["accent"] if selected else visuals["border"]),
                        11, thickness=2 if selected else 1)
            return
        rounding = 12
        draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(visuals["media"]),
                                rounding, target="controls")
        draw_smooth_rect(dl, (lo[0] + 1, lo[1] + 1), (hi[0] - 1, hi[1] - 1),
                         imgui.get_color_u32(visuals["accent"] if selected else visuals["border"]),
                         max(0, rounding - 1), 2 if selected else 1, target="controls")

    def _button_height(self):
        return max(32.0, imgui.get_text_line_height() + 12.0) if self._appearance else 32.0

    def _button(self, key, label, width, *, enabled=True, icon=""):
        if self._appearance:
            imgui.begin_disabled(not enabled)
            try:
                clicked = imgui.invisible_button(key, (max(1.0, width), self._button_height()))
                lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
                primary = "Reference" in key
                visuals = chat_visuals()
                fill = visuals["primary"] if primary else visuals["button"]
                tint = visuals["primary_text"] if primary else visuals["button_text"]
                if imgui.is_item_active():
                    fill = visuals["button_active"] if not primary else fill
                elif imgui.is_item_hovered():
                    fill = visuals["button_hover"] if not primary else fill
                if not enabled:
                    tint = (*tint[:3], .45)
                dl = imgui.get_window_draw_list()
                theme = get_theme()
                rounding = 8
                if theme.radius.corner_style == "THEME":
                    dl.add_rect_filled(lo, hi, imgui.color_convert_float4_to_u32(fill), rounding)
                    dl.add_rect(lo, hi, imgui.get_color_u32(visuals["border"]), rounding, thickness=1)
                else:
                    draw_smooth_rect_filled(dl, lo, hi, imgui.color_convert_float4_to_u32(fill),
                                            rounding, target="controls")
                    draw_smooth_rect(dl, lo, hi, imgui.get_color_u32(visuals["border"]),
                                     rounding, 1, target="controls")
                left = lo[0] + 8
                if icon:
                    draw_centered_icon(dl, (left, lo[1]), (left + 24, hi[1]), icon, (20, 20), tint)
                    left += 28
                self._chat_label(dl, (left, lo[1]), (hi[0] - 8, hi[1]), label, tint, align=(.5, .5))
                clicked = bool(clicked and enabled)
            finally:
                imgui.end_disabled()
        else:
            clicked = scene_button(key, label, size=(max(1.0, width), 32), enabled=enabled,
                                   icon=icon, label_size=imgui.get_font_size())
        self.control_rects[key] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        if imgui.is_item_hovered():
            request_item_tooltip(label)
        return clicked

    def _metadata(self, block):
        return self.metadata.get(str(block.path), _kind(block), str(getattr(block, "preview_path", "")),
                                 binary=bpy.app.binary_path)

    @staticmethod
    def _preview_key(block):
        return str(block.path), str(getattr(block, "preview_path", ""))

    def _remember_preview_size(self, block, width, height):
        if width > 0 and height > 0:
            key = self._preview_key(block)
            self._preview_sizes[key] = (width, height)
            self._preview_sizes.move_to_end(key)
            while len(self._preview_sizes) > 192:
                self._preview_sizes.popitem(last=False)

    def _preview_layout(self, values, width, align_right):
        # Metadata discovered while painting visible cards affects the next
        # frame. Freeze this frame's geometry for both measure and draw.
        keys = tuple(self._preview_key(block) for block in values)
        key = (keys, float(width), align_right)
        frame = imgui.get_frame_count()
        cached = self._preview_layouts.get(key)
        if cached is None or cached[0] != frame:
            specs = tuple((_kind(block), *self._preview_sizes.get(identity, (0, 0)))
                          for block, identity in zip(values, keys))
            cached = frame, media_preview_layout(specs, width, align_right=align_right)
            self._preview_layouts[key] = cached
        self._preview_layouts.move_to_end(key)
        while len(self._preview_layouts) > 64:
            self._preview_layouts.popitem(last=False)
        return cached[1]

    def _draw_group_stack(self, dl, lo, hi):
        """Reserve two visible backing sheets inside the group's hit rectangle."""
        depth = min(12.0, (hi[0] - lo[0]) * .08, (hi[1] - lo[1]) * .08)
        visuals = chat_visuals()
        front_hi = (hi[0] - depth, hi[1] - depth)
        for offset in (depth, depth * .5):
            lower = (lo[0] + offset, lo[1] + offset)
            upper = (front_hi[0] + offset, front_hi[1] + offset)
            dl.add_rect_filled(lower, upper, imgui.get_color_u32(visuals["slot"]), 9)
            dl.add_rect(lower, upper, imgui.get_color_u32(visuals["border"]), 9)
        return lo, front_hi

    def _draw_conversation_badges(self, dl, block, metadata, lo, hi, *, selected=False):
        """Small semantic overlays leave recognizable media covers unobstructed."""
        kind, visuals = _kind(block), chat_visuals()
        side = min(30.0, (hi[0] - lo[0]) * .22, (hi[1] - lo[1]) * .25)
        if side < 10:
            return
        pad = min(7.0, side * .25)
        if kind == "model":
            lower = (lo[0] + pad, lo[1] + pad)
            upper = (lower[0] + side, lower[1] + side)
            dl.add_rect_filled(lower, upper, imgui.get_color_u32(visuals["slot"]), 6)
            dl.add_rect(lower, upper, imgui.get_color_u32(visuals["border"]), 6)
            draw_attachment_icon(dl, lower, upper, kind, (side * .8, side * .8), visuals["text"])
        elif kind == "group" and metadata.members:
            label = str(len(metadata.members))
            label_w, label_h = imgui.calc_text_size(label)
            lower = (lo[0] + pad, lo[1] + pad)
            upper = (min(hi[0] - pad - (side + pad if selected else 0), lower[0] + label_w + 14),
                     min(hi[1] - pad, lower[1] + max(side, label_h + 6)))
            dl.add_rect_filled(lower, upper, imgui.get_color_u32(visuals["slot"]), 6)
            self._chat_label(dl, lower, upper, label, visuals["text"], align=(.5, .5))
        if selected:
            dl.add_rect((lo[0] + 1, lo[1] + 1), (hi[0] - 1, hi[1] - 1),
                        imgui.get_color_u32(visuals["accent"]), 10, thickness=2.5)
            cx, cy = hi[0] - pad - side * .5, lo[1] + pad + side * .5
            dl.add_circle_filled((cx, cy), side * .5, imgui.get_color_u32(visuals["slot"]), 24)
            dl.add_circle((cx, cy), side * .5, imgui.get_color_u32(visuals["accent"]), 24, 1.5)
            dl.add_polyline(((cx - side * .23, cy), (cx - side * .04, cy + side * .19),
                             (cx + side * .26, cy - side * .21)),
                            imgui.get_color_u32(visuals["accent"]), imgui.DrawFlags.NONE, thickness=2.5)

    def _remove_button(self, key, side):
        """Icon-only controls remain visible inside a small thumbnail corner."""
        clicked = scene_button(key, icon="common/chrome/close", size=(side, side),
                               unit=min(1.0, side / 24.0))
        self.control_rects[key] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
        return clicked

    def _draw_type_badge(self, dl, block, lo, hi, *, selected=False, number: int = 0):
        """Compact type markers share the inline reference's icon vocabulary.

        A positive ``number`` replaces the icon with the Ctrl+number slot while
        the shortcut modifier is held.
        """
        side = min(20.0, (hi[0] - lo[0]) * .4, (hi[1] - lo[1]) * .4)
        if side < 8:
            return
        lower = (lo[0] + 2, hi[1] - side - 2)
        upper = (lower[0] + side, lower[1] + side)
        visuals = chat_visuals()
        if number > 0:
            label = str(number)
            text_w, text_h = imgui.calc_text_size(label)
            dl.add_rect_filled(lower, upper, imgui.get_color_u32(visuals["accent"]), 4)
            dl.add_text(((lower[0] + upper[0] - text_w) * .5, (lower[1] + upper[1] - text_h) * .5),
                        imgui.get_color_u32(visuals["text"]), label)
        else:
            dl.add_rect_filled(lower, upper, imgui.get_color_u32(visuals["slot"]), 4)
            dl.add_rect(lower, upper, imgui.get_color_u32(visuals["accent"] if selected else visuals["slot_border"]), 4)
            draw_attachment_icon(dl, lower, upper, _kind(block),
                                 (side * .8, side * .8), visuals["text"])
        if selected:
            dl.add_rect((lo[0] + 1, lo[1] + 1), (hi[0] - 1, hi[1] - 1),
                        imgui.get_color_u32(visuals["accent"]), 10, thickness=2)
            # Shape accompanies the selection color; the remove corner stays free.
            x, y = hi[0] - 10, hi[1] - 9
            dl.add_circle_filled((x, y), 7, imgui.get_color_u32(visuals["slot"]), 16)
            dl.add_polyline(((x - 3, y), (x - .5, y + 2.5), (x + 4, y - 3)),
                            imgui.get_color_u32(visuals["text"]), imgui.DrawFlags.NONE, thickness=1.5)

    def highlight_attachment(self, identity, *, key="composer"):
        """Paint the referenced thumbnail after this frame's editor hover resolves."""
        self.linked_highlight_id = ""
        if not identity or self._compact_clip is None or self._app is None:
            return False
        if get_asset_drag(self._app).payload is not None:
            return False
        values = self._identities.get(key, {})
        canonical = next((candidate_id for candidate_id, block in values.items()
                          if identity == candidate_id or identity in getattr(block, "reference_aliases", ())), "")
        rect = self.card_rects.get((key, canonical))
        if not rect or not imgui.is_rect_visible(*rect):
            return False
        lo, hi = rect
        dl = imgui.get_window_draw_list()
        dl.push_clip_rect(*self._compact_clip, True)
        try:
            dl.add_rect((lo[0] + 1, lo[1] + 1), (hi[0] - 1, hi[1] - 1),
                        imgui.get_color_u32(chat_visuals()["accent"]), 10, thickness=2)
        finally:
            dl.pop_clip_rect()
        self.linked_highlight_id = canonical
        return True

    def _draw_preview_state(self, dl, block, metadata, lo, hi):
        """Only essential state and group size overlay conversation previews."""
        if hi[0] - lo[0] <= 16 or hi[1] - lo[1] <= 16:
            return
        state = metadata.state
        if state in {"loading", "missing", "error"}:
            label = _T("Loading…") if state == "loading" else (
                _T("Asset source is unavailable") if state == "missing" else _T("Failed"))
            height = min(hi[1] - lo[1] - 14, imgui.get_text_line_height() + 6)
            lower, upper = (lo[0] + 7, hi[1] - 7 - height), (hi[0] - 7, hi[1] - 7)
            visuals = chat_visuals()
            dl.add_rect_filled(lower, upper, imgui.get_color_u32(visuals["slot"]), 6)
            self._chat_label(dl, lower, upper, label,
                             visuals["muted"] if state == "loading" else visuals["danger"], align=(.5, .5))

    def _tex(self, block, metadata):
        hover = self._hover_player
        if (self.player.path == block.path and self.player.frame is not None
                and (hover is None or hover.path != block.path or self.player.playing
                     or self._detail is not None)):
            if self._player_revision != self.player.frame_revision:
                _release_texture(*self._player_tex)
                key = f"genesis:playback:{id(self)}:{self.player.frame_revision}"
                tex_id = _create_frame_texture(key, self.player.frame)
                self._player_tex, self._player_revision = (key, tex_id), self.player.frame_revision
            return self._player_tex[1]
        if hover is not None and hover.path == block.path and hover.frame is not None:
            if self._hover_revision != hover.frame_revision:
                _release_texture(*self._hover_tex)
                key = f"genesis:hover:{id(self)}:{hover.frame_revision}"
                self._hover_tex = (key, _create_frame_texture(key, hover.frame))
                self._hover_revision = hover.frame_revision
            return self._hover_tex[1]
        if metadata.preview_path:
            return TexturePool.get_tex_id(metadata.preview_path)
        if metadata.frame is not None:
            identity = (block.path, id(metadata.frame))
            cached = self._textures.get(identity)
            if cached is None:
                key = f"genesis:cover:{id(self)}:{id(metadata.frame)}"
                cached = (key, _create_frame_texture(key, metadata.frame))
                self._textures[identity] = cached
            self._textures.move_to_end(identity)
            while len(self._textures) > 48:
                _old, values = self._textures.popitem(last=False)
                _release_texture(*values)
            return cached[1]
        return None

    def _paint_preview(self, block, metadata, lo, hi, *, interactive=False, compact=False):
        dl = imgui.get_window_draw_list()
        tex_id = self._tex(block, metadata)
        texture = TexturePool.get_tex(tex_id) if tex_id else None
        kind = _kind(block)
        if texture is not None and texture is not TexturePool._placeholder_tex and texture.width and texture.height:
            self._remember_preview_size(block, texture.width, texture.height)
            ratio = max(texture.width, texture.height)
            CustomWidgets.draw_fitted_image(dl, tex_id, lo, hi, texture.width / ratio, texture.height / ratio, 10)
        elif kind == "group" and metadata.members:
            gap = 4
            side_w, side_h = (hi[0] - lo[0] - gap) / 2, (hi[1] - lo[1] - gap) / 2
            for index, member in enumerate(metadata.members[:4]):
                p = (lo[0] + (index % 2) * (side_w + gap), lo[1] + (index // 2) * (side_h + gap))
                m = self._metadata(member)
                self._paint_preview(member, m, p, (p[0] + side_w, p[1] + side_h), compact=compact)
        elif kind == "audio" and metadata.waveform:
            available = max(1.0, hi[0] - lo[0] - 20)
            count = len(metadata.waveform)
            color = imgui.get_color_u32(self._visuals()["accent"])
            cy = (lo[1] + hi[1]) * .5
            half = max(1, (hi[1] - lo[1]) * .35)
            levels = waveform_display_levels(metadata.waveform)
            if any(levels):
                for index, amplitude in enumerate(levels):
                    x = lo[0] + 10 + available * (index + .5) / count
                    extent = max(.7, half * amplitude)
                    dl.add_line((x, cy - extent), (x, cy + extent), color, max(1, available / count * .58))
            else:
                dl.add_line((lo[0] + 10, cy), (hi[0] - 10, cy), color, 1)
        else:
            draw_attachment_icon(dl, lo, hi, kind, (min(hi[0] - lo[0], 70), min(hi[1] - lo[1], 70)),
                                 self._visuals()["muted"])
            if kind == "audio" and not compact and not self._appearance:
                # Honest placeholder until actual sampled PCM data is ready.
                self._label(dl, (lo[0] + 8, hi[1] - 28), (hi[0] - 8, hi[1]), _T("Audio"), muted=True, center=True)
        hover_playing = (self._hover_player is not None and self._hover_player.path == block.path
                         and self._hover_player.frame is not None and self._hover_player.playing)
        if interactive and kind in {"video", "audio"} and not hover_playing:
            cx, cy = (lo[0] + hi[0]) * .5, (lo[1] + hi[1]) * .5
            dl.add_circle_filled((cx, cy), 19, imgui.get_color_u32((.02, .03, .04, .8)), 24)
            # The playback glyph sits over a deliberately dark media overlay.
            color = imgui.get_color_u32((.96, .97, .98, 1.0))
            if self.player.path == block.path and self.player.playing:
                dl.add_rect_filled((cx - 7, cy - 8), (cx - 2, cy + 8), color)
                dl.add_rect_filled((cx + 2, cy - 8), (cx + 7, cy + 8), color)
            else:
                dl.add_triangle_filled((cx - 5, cy - 9), (cx - 5, cy + 9), (cx + 9, cy), color)
        return tex_id

    def _meta_text(self, block, metadata):
        kind = _kind(block)
        label = _T(_KIND_LABELS.get(kind, "File"))
        if metadata.state == "missing":
            return _T("Asset source is unavailable")
        if kind == "group" and metadata.members:
            return f"{label} · {len(metadata.members)}"
        if kind in {"video", "audio"} and metadata.duration:
            return f"{label} · {format_time(metadata.duration)}"
        if kind == "image" and metadata.width and metadata.height:
            return f"{metadata.width} × {metadata.height}"
        suffix = Path(block.path).suffix.lstrip(".").upper()
        return f"{label} · {suffix}" if suffix else label

    def _reference(self, app, session_id, blocks, *, video_as_frame=False):
        try:
            return app.agent_panel.reference_transcript_assets(session_id, list(blocks), video_as_frame=video_as_frame)
        except Exception as exc:
            app.push_error_message(_T(str(exc)))
            return False

    def _save(self, app, blocks, *, session_id: str = ""):
        detach_scene = bool(session_id) and not app.agent_panel.service.session_matches_current_project(session_id)
        # Capture ownership and immutable portable payloads before the worker
        # starts. Later draws or file switches cannot reattach old scene state.
        values = tuple(value for block in blocks if (value := _payload(block, detach_scene=detach_scene)) is not None)
        if not values or self._save_busy:
            return
        epoch = self._epoch
        self._save_busy = True

        def done(assets, error):
            if epoch != self._epoch:
                return
            self._save_busy = False
            if not app.is_closed():
                app.push_error_message(_T(str(error))) if error else app.push_success_message(_T("Added to asset library"))
        try:
            AssetLibraryService.get_instance().import_dragged_assets_async(values, done)
        except Exception as exc:
            self._save_busy = False
            app.push_error_message(_T(str(exc)))

    def _start(self, app, block):
        hover = getattr(app, "_genesis_hover_media", None)
        if hover is not None:
            hover._stop_hover()
        self._stop_hover()
        previous = getattr(app, "_genesis_active_media", None)
        if previous is not None and previous is not self:
            previous.player.stop()
        app._genesis_active_media = self
        hover = getattr(app, "video_preview", None)
        if hover is not None:
            hover._close_playback()
        if self.player.path == block.path and not self.player.error:
            self.player.toggle()
        else:
            self._player_revision = -1
            initial = getattr(block, "video_time", -1.0)
            self.player.open(block.path, _kind(block), binary=bpy.app.binary_path,
                             position=initial if initial >= 0 else None)

    def draw(self, app, blocks, session_id="", key="", compact=False, allow_actions=True,
             on_remove=None, source_list_id="", selected_ids=None, on_remove_member=None,
             *, width=None, appearance="", selection_group="", candidates=None, show_selection_actions=True,
             on_clear: Callable[[], None] | None = None, clear_tooltip: str = "",
             shortcut_numbers: bool = False):
        """Visual groups can share selection by passing one complete candidate list.

        ``key`` owns card and popup IDs; ``selection_group`` owns selection and
        the Shift-click anchor. The caller shows batch actions only on its last
        visual group. Width is bounded by the current window's available width.
        ``shortcut_numbers`` labels the first compact cards with their Ctrl+number slot.
        """
        previous_appearance = self._appearance
        self._appearance = appearance if appearance in {"chat_white", "chat_blue"} else ""
        if compact:
            self.card_rects.clear()
            self.control_rects.clear()
            self._identities.clear()
            self.linked_highlight_id = ""
            self._compact_clip = None
        try:
            return self._draw_cards(app, blocks, session_id, key, compact, allow_actions,
                                    on_remove, source_list_id, selected_ids, on_remove_member,
                                    width=width, selection_group=selection_group, candidates=candidates,
                                    show_selection_actions=show_selection_actions,
                                    on_clear=on_clear if compact else None, clear_tooltip=clear_tooltip,
                                    shortcut_numbers=shortcut_numbers and compact)
        finally:
            self._appearance = previous_appearance

    def _draw_cards(self, app, blocks, session_id, key, compact, allow_actions,
                    on_remove, source_list_id, selected_ids, on_remove_member,
                    *, width, selection_group, candidates, show_selection_actions, on_clear, clear_tooltip,
                    shortcut_numbers=False):
        values = tuple(block for block in blocks if getattr(block, "path", ""))
        if not values and on_clear is None:
            return 0.0
        self._app = app
        self.player.tick()
        if self.player.playing and self._detail is not None and time.monotonic() - self._detail_seen > 1.0:
            self.player.pause()
        group = str(key or source_list_id or "media")
        selection_scope = str(selection_group or group)
        available_candidates = candidates() if callable(candidates) else candidates
        all_values = OrderedDict((attachment_key(block), block) for block in
                                 (values if available_candidates is None else available_candidates)
                                 if getattr(block, "path", ""))
        # Include the drawn group if a caller supplied an incomplete candidate list.
        all_values.update((attachment_key(block), block) for block in values)
        ordered = tuple(all_values)
        self._identities[selection_scope] = all_values
        selected = selected_ids if selected_ids is not None else self._selection.setdefault(selection_scope, set())
        selected.intersection_update(ordered)
        available_width = max(1.0, imgui.get_content_region_avail()[0])
        width = available_width if width is None else max(1.0, min(available_width, float(width)))
        action_height = self._button_height()
        preview_only = bool(self._appearance) and not compact
        if preview_only:
            for action in ("##MediaReference", "##MediaSave"):
                self.control_rects.pop(action, None)
            if self._detail is None:
                for action in ("##MediaReferenceSelected", "##MediaSaveSelected"):
                    self.control_rects.pop(action, None)
        layout = (self._preview_layout(values, width, self._appearance == "chat_blue") if preview_only else
                  media_grid(len(values) + int(on_clear is not None), width, compact=compact, actions=allow_actions,
                             line_height=imgui.get_text_line_height(), action_height=action_height))
        start = tuple(imgui.get_cursor_screen_pos())
        if compact:
            self._compact_clip = (start, (start[0] + width, start[1] + layout.height))
        open_requested = None
        remove_requested = None
        clear_requested = False
        imgui.push_id(f"GenesisMedia:{id(self)}:{session_id}:{group}")
        try:
            for index, block in enumerate(values):
                identity = attachment_key(block)
                if preview_only:
                    relative_lo, relative_hi = layout.rects[index]
                    lo = (start[0] + relative_lo[0], start[1] + relative_lo[1])
                    hi = (start[0] + relative_hi[0], start[1] + relative_hi[1])
                    card_width, card_height = hi[0] - lo[0], hi[1] - lo[1]
                    preview_height = card_height
                else:
                    card_width, card_height, preview_height = layout.card_width, layout.card_height, layout.preview_height
                    lo = (start[0] + index % layout.columns * (card_width + layout.gap),
                          start[1] + index // layout.columns * (card_height + layout.gap))
                    hi = (lo[0] + card_width, lo[1] + card_height)
                self.card_rects[(group, identity)] = (lo, hi)
                if not imgui.is_rect_visible(lo, hi):
                    continue
                metadata = self._metadata(block)
                self._remember_preview_size(block, metadata.width, metadata.height)
                dl = imgui.get_window_draw_list()
                front_lo, front_hi = self._draw_group_stack(dl, lo, hi) if preview_only and _kind(block) == "group" else (lo, hi)
                self._surface(dl, front_lo, front_hi, selected=identity in selected and not (compact or preview_only))
                imgui.push_id(identity)
                try:
                    inset = min(3.0 if compact or preview_only else 7.0, card_width * .05 if preview_only else card_width * .1)
                    pmin = (front_lo[0] + inset, front_lo[1] + inset)
                    pmax = ((front_hi[0] - inset, front_hi[1] - inset) if preview_only else
                            (hi[0] - inset, lo[1] + preview_height - (inset if compact else 0)))
                    # The complete visible card owns input, including group
                    # backing sheets and its corner badges. Draft tiles keep
                    # their inset preview so the close control retains ownership.
                    hit_min, hit_max = (lo, hi) if preview_only else (pmin, pmax)
                    imgui.set_cursor_screen_pos(hit_min)
                    imgui.set_next_item_allow_overlap()
                    clicked = imgui.invisible_button("##MediaPreview", (max(1, hit_max[0] - hit_min[0]), max(1, hit_max[1] - hit_min[1])),
                                                     imgui.ButtonFlags.ENABLE_NAV)
                    self.control_rects[(group, identity, "preview")] = (hit_min, hit_max)
                    self.control_rects[(group, identity, "preview_content")] = (pmin, pmax)
                    hovered = imgui.is_item_hovered()
                    io = imgui.get_io()
                    keyboard_menu = imgui.is_item_focused() and io.key_shift and imgui.is_key_pressed(imgui.Key.KEY_F10, False)
                    if imgui.is_item_clicked(imgui.MouseButton.RIGHT) or keyboard_menu:
                        # Open the shared asset menu at the pointer while
                        # preserving the current selection and drag behavior.
                        self._stop_hover()
                        if self._context_menu is None:
                            self._context_menu = _conversation_context_menu(self)
                        self._context_menu_group = group
                        self._context_menu.request_open((self, block, group))
                    if imgui.is_item_clicked(imgui.MouseButton.LEFT):
                        # Keep an existing batch intact while Shift-dragging it
                        # as a resource group. A released click still selects a range.
                        if not (io.key_shift and identity in selected and len(selected) > 1):
                            self._anchors[selection_scope] = select_media(ordered, selected, self._anchors.get(selection_scope), identity,
                                                                          ctrl=io.key_ctrl, shift=io.key_shift)
                    if clicked and io.key_shift:
                        self._anchors[selection_scope] = select_media(ordered, selected, self._anchors.get(selection_scope), identity,
                                                                      ctrl=io.key_ctrl, shift=True)
                    if preview_only and _kind(block) == "video":
                        self._video_hover(app, block, group, hovered=hovered and not clicked,
                                          available=metadata.state not in {"missing", "error"})
                    tex_id = self._paint_preview(block, metadata, pmin, pmax, interactive=not compact, compact=compact)
                    if compact:
                        number = index + 1 if shortcut_numbers and index < NUMBER_SHORTCUT_COUNT else 0
                        self._draw_type_badge(dl, block, lo, hi, selected=identity in selected, number=number)
                    if preview_only:
                        self._draw_conversation_badges(dl, block, metadata, lo, hi, selected=identity in selected)
                        self._draw_preview_state(dl, block, metadata, lo, hi)
                    # Building a selected batch normalizes every local-reference
                    # evidence tree. Only the owning gesture needs that snapshot;
                    # passive thumbnails must not rebuild it on every draw.
                    if imgui.is_item_active() or imgui.is_item_clicked(imgui.MouseButton.LEFT):
                        dragged = [candidate for candidate_id, candidate in all_values.items() if candidate_id in selected] if identity in selected else [block]
                        detach_scene = bool(session_id) and not app.agent_panel.service.session_matches_current_project(session_id)
                        payload = bundle_asset_payloads(value for candidate in dragged
                            if (value := _payload(candidate, source_list_id, detach_scene=detach_scene)) is not None)
                        if payload is not None:
                            asset_drag_source(app, payload, tex_id or 0)
                    if self._hover_target is not None and get_asset_drag(app).payload is not None:
                        self._stop_hover()
                    if clicked and not io.key_ctrl and not io.key_shift:
                        open_requested = block
                        if _kind(block) in {"video", "audio"} and metadata.state != "missing":
                            self._start(app, block)
                        elif self.player.path and self.player.path != block.path:
                            self.player.pause()
                    if hovered and not compact and not preview_only:
                        details = [getattr(block, "name", "") or Path(block.path).name, self._meta_text(block, metadata)]
                        if metadata.size_bytes:
                            details.append(format_bytes(metadata.size_bytes))
                        if metadata.error:
                            details.append(_T(metadata.error))
                        request_item_tooltip("\n".join(details))
                    if not compact and not preview_only:
                        row_h = imgui.get_text_line_height()
                        name = str(getattr(block, "name", "") or Path(block.path).name)
                        self._label(dl, (lo[0] + 10, pmax[1] + 4), (hi[0] - 10, pmax[1] + 4 + row_h), name)
                        self._label(dl, (lo[0] + 10, pmax[1] + 4 + row_h), (hi[0] - 10, pmax[1] + 4 + row_h * 2),
                                    self._meta_text(block, metadata), muted=True)
                    if allow_actions and not compact and not preview_only:
                        imgui.set_cursor_screen_pos((lo[0] + 7, hi[1] - action_height - 6))
                        button_w = max(1, (card_width - 20) / 2)
                        if self._button("##MediaReference", _T("Use as reference"), button_w, enabled=metadata.state != "missing"):
                            self._reference(app, session_id, [block])
                        imgui.same_line(0, 6)
                        if self._button("##MediaSave", _T("Save to assets"), button_w, enabled=not self._save_busy and metadata.state != "missing"):
                            self._save(app, [block], session_id=session_id)
                    remove_hovered = False
                    if on_remove is not None:
                        side = min(20.0 if compact else 26.0, card_width, card_height)
                        imgui.set_cursor_screen_pos((hi[0] - side, lo[1]))
                        if self._remove_button("##MediaRemove", side):
                            remove_requested = block
                        self.control_rects[(group, identity, "remove")] = self.control_rects["##MediaRemove"]
                        remove_hovered = imgui.is_item_hovered()
                        if remove_hovered:
                            request_item_tooltip(_T("Remove attachment"))
                    if compact and hovered and not remove_hovered and get_asset_drag(app).payload is None:
                        dl.add_rect((lo[0] + 1, lo[1] + 1), (hi[0] - 1, hi[1] - 1),
                                    imgui.get_color_u32(chat_visuals()["accent"]), 10, thickness=1.5)
                        self.draw_hover(app, block)
                finally:
                    imgui.pop_id()
            if on_clear is not None:
                # This last tile shares geometry and paint with the attachments,
                # but never joins their identity, selection or drag payload lists.
                index = len(values)
                lo = (start[0] + index % layout.columns * (layout.card_width + layout.gap),
                      start[1] + index // layout.columns * (layout.card_height + layout.gap))
                hi = (lo[0] + layout.card_width, lo[1] + layout.card_height)
                self.control_rects[(group, "clear")] = (lo, hi)
                imgui.set_cursor_screen_pos(lo)
                clear_requested = imgui.invisible_button("##MediaClearReferences", (layout.card_width, layout.card_height))
                dl = imgui.get_window_draw_list()
                hovered, active = imgui.is_item_hovered(), imgui.is_item_active()
                self._surface(dl, lo, hi)
                visuals = chat_visuals()
                if hovered or active:
                    dl.add_rect_filled((lo[0] + 2, lo[1] + 2), (hi[0] - 2, hi[1] - 2),
                                       imgui.get_color_u32((*visuals["danger"][:3], .24 if active else .12)), 10)
                side = min(layout.card_width, layout.card_height) * .6
                draw_centered_icon(dl, lo, hi, material_icon("delete"), (side, side),
                                   visuals["danger"] if hovered or active else visuals["text"])
                if hovered:
                    request_item_tooltip(clear_tooltip or _T("Clear references"))
            imgui.set_cursor_screen_pos(start)
            imgui.dummy((width, layout.height))
            used_height = layout.height
            if len(selected) > 1 and allow_actions and show_selection_actions and not preview_only:
                selected_values = [block for identity, block in all_values.items() if identity in selected]
                label = _T("Reference selected") + f" · {len(selected_values)}"
                imgui.set_cursor_screen_pos((start[0], imgui.get_cursor_screen_pos()[1]))
                if self._button("##MediaReferenceSelected", label, width):
                    self._reference(app, session_id, selected_values)
                imgui.set_cursor_screen_pos((start[0], imgui.get_cursor_screen_pos()[1]))
                if self._button("##MediaSaveSelected", _T("Save selected to assets"), width, enabled=not self._save_busy):
                    self._save(app, selected_values, session_id=session_id)
                used_height = max(used_height, imgui.get_cursor_screen_pos()[1] - start[1] - imgui.get_style().item_spacing[1])
            # The card group has a stable ID scope across message order and
            # scrolling. Do not render its popup under another message's IDs.
            if self._context_menu is not None and self._context_menu_group == group:
                self._context_menu_seen = int(imgui.get_frame_count())
                self._context_menu.draw(app)
            if self._pending_detail is not None and self._pending_detail[1] == group:
                open_requested, _group = self._pending_detail
                self._pending_detail = None
            if open_requested is not None:
                self._stop_hover()
                self._detail, self._detail_key = open_requested, group
                self._detail_selection_key = selection_scope
                self._detail_seen = time.monotonic()
                imgui.open_popup("##MediaDetails")
            if self._detail is not None and self._detail_key == group:
                card_appearance = self._appearance
                self._appearance = ""
                try:
                    self._draw_details(app, session_id, allow_actions,
                                       on_remove_member=on_remove_member if compact else None)
                finally:
                    self._appearance = card_appearance
        finally:
            imgui.pop_id()
        if (self._hover_target is not None and self._hover_target[0] == group
                and self._hover_frame != imgui.get_frame_count()):
            self._stop_hover()
        if clear_requested:
            on_clear()
        elif remove_requested is not None:
            on_remove(remove_requested)
        return used_height

    def _draw_transport(self, app, block, metadata, width, session_id, allow_actions):
        active = self.player.path == block.path
        label = _T("Pause") if active and self.player.playing else _T("Play")
        if self._button("##MediaPlayPause", label, min(110, width)):
            self._start(app, block)
        imgui.same_line()
        silenced = self.player.silenced
        if self._button("##MediaMute", _T("Muted") if silenced else _T("Unmute") if self.player.muted else _T("Mute"),
                        min(110, max(1, width - 120)), enabled=not silenced):
            self.player.set_muted(not self.player.muted)
        if silenced and imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
            request_item_tooltip(_T("Efficient mode mutes all playback"))
        if active:
            position, duration = self.player.position, self.player.duration or metadata.duration
            if self.player.loading:
                imgui.text(_T("Loading…"))
            elif self.player.error:
                imgui.text_wrapped(_T(self.player.error))
            imgui.text(f"{format_time(position)} / {format_time(duration)}")
            if duration > 0:
                pmin = tuple(imgui.get_cursor_screen_pos())
                imgui.invisible_button("##MediaTimeline", (max(1, width), 28))
                pmax = tuple(imgui.get_item_rect_max())
                self.control_rects["timeline"] = (pmin, pmax)
                dl = imgui.get_window_draw_list()
                cy = (pmin[1] + pmax[1]) * .5
                visuals = surface_visuals()
                dl.add_line((pmin[0], cy), (pmax[0], cy), imgui.get_color_u32(visuals["border"]), 5)
                end = pmin[0] + max(0, min(1, position / duration)) * width
                dl.add_line((pmin[0], cy), (end, cy), imgui.get_color_u32(visuals["accent"]), 5)
                dl.add_circle_filled((end, cy), 5, imgui.get_color_u32(visuals["text"]), 16)
                # Explicit press/release seeking: hovering never seeks or starts decoding.
                if imgui.is_item_clicked(imgui.MouseButton.LEFT):
                    self.player.seek(max(0, min(1, (imgui.get_mouse_pos()[0] - pmin[0]) / max(1, width))) * duration)
            if allow_actions and _kind(block) == "video" and self.player.frame is not None:
                if self._button("##MediaReferenceFrame", _T("Reference current frame"), width):
                    self.player.pause()
                    current = _as_file(block, video_frame=self.player.frame.frame_index,
                                       video_time=float(self.player.frame.pts), preview_path="")
                    self._reference(app, session_id, [current], video_as_frame=True)

    def _detail_actions(self, block: "PendingAttachment | FileBlock | ImageBlock",
                        metadata: "MediaMetadata", *, owned: bool,
                        allow_actions: bool, selected_count: int) -> "tuple[MediaDetailAction, ...]":
        actions = []
        kind = _kind(block)
        source_available = metadata.state != "missing"
        if kind in {"image", "video", "model"}:
            reason = ""
            if not block.local_reference:
                if not source_available:
                    reason = _T("Asset source is unavailable")
                elif metadata.state == "error":
                    reason = _T("The preview could not be prepared. Reopen this resource to retry.")
                elif kind == "model" and not (block.preview_path or metadata.preview_path):
                    reason = _T("Place the model in the scene to sample its surface or material")
            label = ("Review local reference" if block.local_reference else
                     "Select preview region" if kind == "model" else "Select region")
            actions.append(MediaDetailAction("##MediaPickLocalReference",
                _T(label), "common/actions/eyedropper", enabled=not reason,
                tooltip=reason or (_T("Select a region from the model preview image")
                                   if kind == "model" and not block.local_reference else "")))
        if block.local_reference:
            actions.append(MediaDetailAction("##MediaFocusLocalReference", _T("Locate local reference"),
                "navigation/minimap", enabled=owned,
                tooltip="" if owned else _T("Open the original project to locate this reference")))
        if allow_actions:
            actions.append(MediaDetailAction("##MediaDetailSave",
                _T("Importing assets..." if self._save_busy else "Save to assets"),
                "context_menu/export", enabled=not self._save_busy and source_available))
            if selected_count > 1:
                actions.append(MediaDetailAction("##MediaSaveSelected",
                    _T("Save selected to assets") + f" · {selected_count}",
                    "context_menu/export", enabled=not self._save_busy))
            if kind == "video" and self.player.path == block.path and self.player.frame is not None:
                actions.append(MediaDetailAction("##MediaReferenceFrame", _T("Reference current frame"),
                    "material_symbols/photo_camera", enabled=source_available,
                    tooltip=_T("Add the current video frame as an image reference")))
            actions.append(MediaDetailAction("##MediaDetailReference",
                _T("Reference video" if kind == "video" else "Use as reference"),
                "material_symbols/add_link", primary=selected_count < 2, enabled=source_available,
                tooltip=_T("Add the original video to the conversation references") if kind == "video" else ""))
            if selected_count > 1:
                actions.append(MediaDetailAction("##MediaReferenceSelected",
                    _T("Reference selected") + f" · {selected_count}", "material_symbols/add_link", primary=True))
        return tuple(actions)

    def _draw_detail_actions(self, actions: "tuple[MediaDetailAction, ...]",
                             layout: "MediaDetailLayout", unit: float) -> str:
        origin = tuple(imgui.get_cursor_screen_pos())
        clicked = ""
        for action, (x, y, width, height) in zip(actions, layout.rects):
            imgui.set_cursor_screen_pos((origin[0] + x, origin[1] + y))
            if scene_button(action.key, action.label, icon=action.icon, size=(width, height),
                            unit=unit, label_size=imgui.get_font_size() / unit,
                            primary=action.primary, enabled=action.enabled):
                clicked = action.key
            self.control_rects[action.key] = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
            if imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
                request_item_tooltip(action.tooltip or action.label)
        imgui.set_cursor_screen_pos(origin)
        imgui.dummy((max((x + width for x, _, width, _ in layout.rects), default=1.), layout.height))
        return clicked

    def _activate_detail_action(self, key: str, app: "AIStudio", session_id: str,
                                block: "PendingAttachment | FileBlock | ImageBlock",
                                selected: "list[PendingAttachment | FileBlock | ImageBlock]") -> None:
        if key == "##MediaPickLocalReference":
            source = local_reference_input(block)
            if _kind(block) == "model" and not source.preview_path:
                source = replace(source, preview_path=self._metadata(block).preview_path)
            if _kind(block) == "video" and self.player.path == block.path and self.player.frame is not None:
                source = replace(source, video_frame=self.player.frame.frame_index,
                                 video_time=float(self.player.frame.pts))
            portable = bool(session_id) and not app.agent_panel.service.session_matches_current_project(session_id)
            if app.local_references.open_attachment(source, session_id, portable=portable):
                self.player.pause()
                imgui.close_current_popup()
                self._detail = None
        elif key == "##MediaFocusLocalReference":
            self.player.pause()
            imgui.close_current_popup()
            self._detail = None
            app.local_references.focus(block.local_reference)
        elif key == "##MediaDetailReference":
            self._reference(app, session_id, [block])
        elif key == "##MediaDetailSave":
            self._save(app, [block], session_id=session_id)
        elif key == "##MediaReferenceSelected":
            self._reference(app, session_id, selected)
        elif key == "##MediaSaveSelected":
            self._save(app, selected, session_id=session_id)
        elif key == "##MediaReferenceFrame" and self.player.frame is not None:
            self.player.pause()
            current = _as_file(block, video_frame=self.player.frame.frame_index,
                               video_time=float(self.player.frame.pts), preview_path="")
            self._reference(app, session_id, [current], video_as_frame=True)

    def _draw_details(self, app: "AIStudio", session_id: str, allow_actions: bool, *,
                      on_remove_member: "Callable | None" = None) -> None:
        unit = ui_unit(app.screen_scale)
        width = max(120.0, min(720.0 * unit, app.screen_width - 32 * unit))
        height = max(180.0, min(660.0 * unit, app.screen_height - 32 * unit))
        imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
        flags = imgui.WindowFlags.NO_SAVED_SETTINGS
        if not imgui.begin_popup("##MediaDetails", flags):
            if self._detail is not None:
                self.player.pause()
                self._detail = None
            return
        remove_member = None
        imgui.push_font(app.font_manager.bold_font, 14 * unit * app.font_manager.font_scale)
        try:
            self._detail_seen = time.monotonic()
            block = self._detail
            metadata = self._metadata(block)
            kind = _kind(block)
            width = max(1., imgui.get_content_region_avail()[0])
            header = draw_panel_header(
                app.font_manager, self._detail_header_state, "##ConversationMediaHeader",
                _DETAIL_TITLES.get(kind, "File preview"), _DETAIL_ICONS.get(kind, "common/status/info"),
                compact=True,
            )
            cx, cy, cw, ch = header.close_rect
            self.control_rects["##MediaDetailsClose"] = ((cx, cy), (cx + cw, cy + ch))
            if header.closed:
                self.player.pause()
                self._detail = None
                imgui.close_current_popup()
                return
            file_name = block.name or Path(block.path).name
            lo = tuple(imgui.get_cursor_screen_pos())
            imgui.dummy((width, imgui.get_text_line_height()))
            self._label(imgui.get_window_draw_list(), lo, tuple(imgui.get_item_rect_max()), file_name, muted=True)
            if imgui.is_item_hovered():
                request_item_tooltip(file_name)
            info = self._meta_text(block, metadata)
            if metadata.size_bytes > 0:
                info += " · " + format_bytes(metadata.size_bytes)
            imgui.text_disabled(info)
            owned = not session_id or app.agent_panel.service.session_matches_current_project(session_id)
            identities = self._selection.get(self._detail_selection_key, set())
            selected = ([value for identity, value in self._identities.get(self._detail_selection_key, {}).items()
                         if identity in identities] if attachment_key(block) in identities and len(identities) > 1 else [])
            actions = self._detail_actions(block, metadata, owned=owned,
                allow_actions=allow_actions, selected_count=len(selected))
            layout = media_detail_action_layout(
                tuple(imgui.calc_text_size(action.label)[0] + 70 * unit for action in actions),
                width, 8 * unit, max(40 * unit, imgui.get_text_line_height() + 16 * unit),
                primary_index=next((index for index, action in enumerate(actions) if action.primary), None))
            footer_height = layout.height + 16 * unit if actions else 0.
            body_origin = tuple(imgui.get_cursor_screen_pos())
            # Keep a usable scrollable preview even in unusually short windows;
            # the outer popup can scroll when the footer cannot fit beneath it.
            content_height = max(80 * unit, imgui.get_content_region_avail()[1] - footer_height)
            if imgui.begin_child("##MediaDetailContent", (width, content_height)):
                try:
                    body_width = max(1., imgui.get_content_region_avail()[0])
                    transport = 100 * unit if kind in {"audio", "video"} else 0.
                    preview_h = max(80 * unit, min(body_width * .62, content_height - transport))
                    lo = tuple(imgui.get_cursor_screen_pos())
                    imgui.invisible_button("##MediaLargePreview", (body_width, preview_h))
                    self._paint_preview(block, metadata, lo, tuple(imgui.get_item_rect_max()))
                    if kind in {"audio", "video"}:
                        self._draw_transport(app, block, metadata, body_width, session_id, False)
                    elif kind == "model":
                        imgui.text_wrapped(_T("Original model with an image preview"))
                    if block.local_reference:
                        context = block.local_reference.get("context_path", "")
                        if context:
                            imgui.text(_T("Local reference context"))
                            tex_id = TexturePool.get_tex_id(context)
                            if tex_id:
                                context_min = tuple(imgui.get_cursor_screen_pos())
                                context_size = (body_width, min(220.0 * unit, body_width * .45))
                                imgui.dummy(context_size)
                                texture = TexturePool.get_tex(tex_id)
                                if texture is not None:
                                    CustomWidgets.draw_fitted_image(imgui.get_window_draw_list(), tex_id, context_min,
                                        (context_min[0] + context_size[0], context_min[1] + context_size[1]),
                                        texture.width, texture.height, 8 * unit)
                    if kind == "group" and metadata.members:
                        for index, member in enumerate(metadata.members):
                            imgui.push_id(index)
                            try:
                                line = _T(_KIND_LABELS.get(_kind(member), "File")) + " · " + (member.name or Path(member.path).name)
                                lo = tuple(imgui.get_cursor_screen_pos())
                                reference_width = min(120 * unit, body_width * .35) if allow_actions else 0.
                                remove_width = min(40 * unit, body_width * .15) if on_remove_member is not None else 0.
                                gap = imgui.get_style().item_spacing[0]
                                row_w = max(1., body_width - reference_width - remove_width
                                            - gap * (int(allow_actions) + int(on_remove_member is not None)))
                                imgui.invisible_button("##MediaMember", (row_w, 36 * unit))
                                hi = tuple(imgui.get_item_rect_max())
                                self._label(imgui.get_window_draw_list(), lo, hi, line)
                                if imgui.is_item_active() or imgui.is_item_clicked(imgui.MouseButton.LEFT):
                                    payload = _payload(member, detach_scene=not owned)
                                    if payload is not None:
                                        asset_drag_source(app, payload)
                                        if get_asset_drag(app).payload is not None:
                                            self.player.pause()
                                            imgui.close_current_popup()
                                            self._detail = None
                                            return
                                if imgui.is_item_hovered():
                                    request_item_tooltip(line)
                                if allow_actions:
                                    imgui.same_line()
                                    if self._button("##MediaReferenceMember", _T("Use as reference"), reference_width):
                                        self._reference(app, session_id, [member])
                                if on_remove_member is not None:
                                    imgui.same_line()
                                    if self._remove_button("##MediaRemoveMember", remove_width):
                                        remove_member = (block, index)
                                        imgui.close_current_popup()
                                        self._detail = None
                                    if imgui.is_item_hovered():
                                        request_item_tooltip(_T("Remove from resource group"))
                            finally:
                                imgui.pop_id()
                finally:
                    imgui.end_child()
            else:
                imgui.end_child()
            if actions:
                # Anchor the footer explicitly so theme item spacing cannot
                # accumulate after EndChild and push actions below the popup.
                imgui.set_cursor_screen_pos((body_origin[0], body_origin[1] + content_height + 8 * unit))
                imgui.separator()
                imgui.set_cursor_screen_pos((body_origin[0], body_origin[1] + content_height + 16 * unit))
                clicked = self._draw_detail_actions(actions, layout, unit)
                if clicked:
                    self._activate_detail_action(clicked, app, session_id, block, selected)
        finally:
            imgui.pop_font()
            imgui.end_popup()
        if remove_member is not None:
            on_remove_member(*remove_member)
