from __future__ import annotations

from typing import TYPE_CHECKING, Iterator
from pathlib import Path

from slimgui import imgui

from ..core.asset_list import MediaType
from ..core.media_asset import MediaAsset, MediaAssetList, MediaSource, build_media_ref, remove_media_ref
from ..clients.reference_workflow import renumber_reference_slot
from ..descriptors.asset_list import (
    AssetListDescriptorBase,
    frame_range_cell_label,
    hover_preview_allowed,
    prompt_shortcut_modifier,
    reference_cell_label,
    reference_display_label,
)
from ..descriptors.base import PropertyType
from ..descriptors.factory import DescriptorFactory
from ..descriptors.images import AppHelperDraw
from ..descriptors.media_tool_ui import draw_media_tool_toolbar
from ..descriptors.reference_cell import (
    ReferenceCloseButton,
    draw_reference_close_icon,
    reference_close_button,
    render_reference_add_cell,
    render_reference_image_cell,
)
from ..descriptors.render_source_config import (
    RenderSourceConfigPopup,
    draw_render_source_tooltip as draw_virtual_source_tooltip,
)
from ..gui.app.themes import get_theme
from ..gui.asset_drag import asset_drag_source, current_asset_payload
from ..gui.controls import ImageCell
from ..gui.reference_drop_targets import reference_payload
from ..gui.texture import TexturePool
from ..gui.tooltip import HoverRect
from ..gui.video_preview import VideoThumbnailCache, calc_video_hover_preview_size
from ..gui.widgets import mouse_hovering_rect
from ...i18n import _T
from ...utils import get_pref
from ...utils.audio_info import AudioInfo, get_audio_info
from ...utils.mp4_info import MP4Info, get_mp4_info

if TYPE_CHECKING:
    from ..studio import AIStudio

_MP4_INFO_CACHE: dict[str, MP4Info | None] = {}
_AUDIO_INFO_CACHE: dict[str, AudioInfo | None] = {}


def _get_cached_mp4_info(path: str) -> MP4Info | None:
    if path not in _MP4_INFO_CACHE:
        try:
            _MP4_INFO_CACHE[path] = get_mp4_info(path)
        except Exception:
            _MP4_INFO_CACHE[path] = None
    return _MP4_INFO_CACHE[path]


def _get_cached_audio_info(path: str) -> AudioInfo | None:
    if path not in _AUDIO_INFO_CACHE:
        try:
            _AUDIO_INFO_CACHE[path] = get_audio_info(path)
        except Exception:
            _AUDIO_INFO_CACHE[path] = None
    return _AUDIO_INFO_CACHE[path]


def _format_meta_bracket(parts: list[str]) -> str:
    if not parts:
        return ""
    return f" [{' · '.join(parts)}]"


_MEDIA_ICON_NAMES = {
    MediaType.IMAGE: "media/new",
    MediaType.VIDEO: "generation/video",
    MediaType.AUDIO: "material_symbols/graphic_eq",
}

_MEDIA_LABELS = {
    MediaType.IMAGE: "Image",
    MediaType.VIDEO: "Video",
    MediaType.AUDIO: "Audio",
}


@DescriptorFactory.register
class StudioMediaDescriptor(AssetListDescriptorBase):
    ptype: PropertyType = PropertyType.MEDIA_LIST

    def __init__(self, *args, **kwargs):
        self.value: MediaAssetList
        super().__init__(*args, **kwargs)
        self._media_cell = ImageCell(f"##{self.widget_name}_media_cell")
        self._render_source_config = RenderSourceConfigPopup(self.widget_name, _T)
        self.add_custom_display_end(self._display_media_tools)

    def _calc_window_title(self) -> str:
        return "##Media"

    def _texture_source_paths(self) -> Iterator[str]:
        for asset in self.value:
            if asset is None or not asset.path or asset.source_type.is_render_source:
                continue
            if asset.media_type == MediaType.IMAGE:
                yield asset.path
            elif asset.media_type == MediaType.VIDEO and asset.preview_path:
                yield asset.preview_path

    @property
    def accepted_media_types(self) -> tuple[MediaType, ...]:
        raw_accept = self.widget_def.get("accept") or [MediaType.IMAGE, MediaType.VIDEO, MediaType.AUDIO]
        accepted: list[MediaType] = []
        for media_type in raw_accept:
            try:
                accepted.append(MediaType(media_type))
            except ValueError:
                continue
        return tuple(accepted) or (MediaType.IMAGE, MediaType.VIDEO, MediaType.AUDIO)

    def _can_add_asset(self) -> bool:
        limit = self.widget_def.get("limit")
        type_limits = self.widget_def.get("type_limits")
        return any(self.value.can_add(media_type, limit=limit, type_limits=type_limits) for media_type in self.accepted_media_types)

    def _display_media_tools(self, _, wrapper, app: "AIStudio"):
        draw_media_tool_toolbar(self, wrapper, app, id_prefix="Media", tooltip_drawer=self._draw_tool_tips)

    def after_asset_grid(self, _wrapper, app: "AIStudio"):
        self._render_source_config.draw(app)

    def _draw_tool_tips(
        self,
        app: "AIStudio",
        tips: list[str],
        title: str,
        **positioning,
    ):
        AppHelperDraw.draw_tips_with_title(app, tips, title, **positioning)

    def display_empty_asset_cell(self, app: "AIStudio", size: float):
        imgui.begin_group()
        theme = self._frame_theme if self._frame_theme is not None else get_theme()
        pref = get_pref()
        bar_label = reference_cell_label(
            _T("Add"),
            size,
            show_names=pref.show_reference_asset_names,
            shortcut_active=False,
        )
        result = render_reference_add_cell(app, self._media_cell, size, bar_label, theme)
        if result.clicked:
            self.adapter.on_image_action(self.widget_name, "upload_image")
        imgui.end_group()

    def display_asset_cell(self, app: "AIStudio", asset: MediaAsset, size: float, index: int):
        if asset is None:
            return
        is_render_source = asset.source_type.is_render_source
        if not asset.path and not is_render_source:
            return

        icon = self._resolve_asset_icon(asset)
        bar_label = self._asset_bar_label(asset)
        if asset.source_type == MediaSource.VIDEO_FRAME_RANGE:
            app.font_manager.push_content_font()
            try:
                bar_label = frame_range_cell_label(
                    asset,
                    size,
                    _T,
                    lambda text: imgui.calc_text_size(text)[0],
                )
            finally:
                app.font_manager.pop_font()
        # Resolved once by AssetListDescriptorBase.display_content for the
        # current frame; every cell sees the same prompt-input state.
        shortcut_modifier = self._prompt_shortcut_modifier
        if shortcut_modifier is None:
            # Preserve direct-call behavior for lightweight integrations that
            # invoke display_asset_cell outside display_content().
            shortcut_modifier = prompt_shortcut_modifier(self._prompt_input_active)
        shortcut_label_active = False
        if (
            0 <= index < 9
            and shortcut_modifier == "ctrl"
        ):
            bar_label = f"Ctrl+{index + 1}"
            shortcut_label_active = True
        elif (
            not is_render_source
            and shortcut_modifier == "alt"
            and self._reference_binding(asset) is not None
        ):
            shortcut_slot = self._reference_shortcut_slot(asset)
            if shortcut_slot is not None:
                bar_label = f"Alt+{shortcut_slot + 1}"
                shortcut_label_active = True

        imgui.begin_group()
        theme = self._frame_theme if self._frame_theme is not None else get_theme()
        pref = get_pref()
        if asset.source_type == MediaSource.VIDEO_FRAME_RANGE:
            # Compact frame-range values bypass the 70px name threshold but
            # still honor the hide-names toggle; shortcut labels always win.
            display_label = (
                bar_label
                if shortcut_label_active or pref.show_reference_asset_names
                else ""
            )
        else:
            display_label = reference_cell_label(
                bar_label,
                size,
                show_names=pref.show_reference_asset_names,
                shortcut_active=shortcut_label_active,
            )
        result = render_reference_image_cell(
            app, self._media_cell, icon, size, display_label, theme,
            fit_mode=pref.reference_thumbnail_display_mode, virtual=is_render_source,
        )
        self._draw_drag_source(app, asset, index, icon, size)
        pmin, pmax = result.pmin, result.pmax
        is_active = result.active
        cell_mouse_hover = mouse_hovering_rect(pmin, pmax)
        is_hovered = (not is_active) and cell_mouse_hover
        if result.clicked and is_render_source and not (app.io.key_ctrl or app.io.key_shift) and current_asset_payload(app) is None:
            self._render_source_config.request_open(asset, index)

        cell_padding_x = imgui.get_style().cell_padding[0]
        close_state = self._draw_close_and_drop_target(app, index)
        close_mouse_hover = close_state["pmin"] is not None and mouse_hovering_rect(close_state["pmin"], close_state["pmax"])
        drag_dropped = bool(close_state["drag_dropped"])
        self._draw_asset_cell_feedback(
            app,
            asset,
            icon,
            index,
            HoverRect(pmin, pmax),
            close_mouse_hover,
            is_hovered,
            close_state,
            drag_dropped,
            theme=theme,
        )

        imgui.same_line()
        imgui.dummy((cell_padding_x, 0))
        imgui.end_group()

    def _draw_asset_cell_feedback(
        self,
        app: "AIStudio",
        asset: MediaAsset,
        icon: int,
        index: int,
        anchor: HoverRect,
        close_mouse_hover: bool,
        is_hovered: bool,
        close_state: dict[str, object],
        drag_dropped: bool,
        *,
        theme=None,
    ):
        preview_allowed = (
            hover_preview_allowed()
            and not self._render_source_config.suppresses_hover_for(asset)
        )
        if not drag_dropped and is_hovered and preview_allowed:
            self._draw_asset_tooltip(app, asset, icon, index, anchor)
        if not drag_dropped and close_state["pmin"] and (is_hovered or close_mouse_hover):
            self._draw_close_icon(
                close_state["pmin"],
                close_state["pmax"],
                bool(close_state["hovered"]),
                bool(close_state["active"]),
                theme=theme,
            )

    def _get_asset_tex(self, icon: int):
        return TexturePool.get_tex(icon)

    def _draw_drag_source(self, app: "AIStudio", asset: MediaAsset, index: int, icon: int, size: float):
        asset_drag_source(
            app, reference_payload(self, asset, index), icon, (size, size),
            group=f"reference:{id(self.value)}",
            candidates=lambda: [reference_payload(self, value, position) for position, value in enumerate(self.value)],
        )

    def _draw_close_and_drop_target(self, app: "AIStudio", index: int) -> dict[str, object]:
        drag_dropped = current_asset_payload(app) is not None
        close = reference_close_button(f"##{self.title}_{self.widget_name}x", enabled=not drag_dropped)
        if close.clicked:
            removed = self.value.remove(index)
            remove_bindings = getattr(self.adapter, "remove_asset_bindings_for_list_asset", None)
            if callable(remove_bindings):
                remove_bindings(removed.id)
            prompt = self.adapter.get_value("prompt")
            if isinstance(prompt, str):
                self.adapter.set_value(
                    "prompt",
                    remove_media_ref(prompt, removed.media_type, removed.type_seq),
                )
            renumber_reference_slot(self.adapter, self.widget_name)
            persist = getattr(self.adapter, "persist_state", None)
            if callable(persist):
                persist()
        return {"pmin": close.pmin, "pmax": close.pmax, "hovered": close.hovered, "active": close.active,
                "drag_dropped": drag_dropped}

    def _draw_close_icon(self, close_pmin, close_pmax, hovered: bool, active: bool, *, theme=None):
        draw_reference_close_icon(
            ReferenceCloseButton(pmin=close_pmin, pmax=close_pmax, hovered=hovered, active=active),
            get_theme() if theme is None else theme,
        )

    def _resolve_asset_icon(self, asset: MediaAsset) -> int:
        if asset.source_type == MediaSource.VIDEO_FRAME_RANGE:
            return TexturePool.get_tex_id("media/video_frame_range")
        if asset.source_type == MediaSource.FRAME:
            return TexturePool.get_tex_id("media/source_frame")
        if asset.source_type == MediaSource.CAMERA:
            return TexturePool.get_tex_id("media/source_camera")
        if asset.media_type == MediaType.IMAGE and asset.path:
            return TexturePool.get_tex_id(asset.path)
        if asset.media_type == MediaType.VIDEO and asset.path:
            if asset.preview_path and Path(asset.preview_path).is_file():
                return TexturePool.get_tex_id(asset.preview_path)
            fallback = TexturePool.get_tex_id(_MEDIA_ICON_NAMES[MediaType.VIDEO])
            return VideoThumbnailCache.get_tex_id(asset.path, fallback)
        return TexturePool.get_tex_id(_MEDIA_ICON_NAMES.get(asset.media_type, "media/new"))

    def _asset_bar_label(self, asset: MediaAsset) -> str:
        binding = None
        if not asset.source_type.is_render_source:
            binding = self._reference_binding(asset)
        return reference_display_label(
            binding,
            build_media_ref(asset),
            asset=asset,
            translate=_T,
        )

    def _draw_asset_tooltip(
        self,
        app: "AIStudio",
        asset: MediaAsset,
        icon: int,
        index: int,
        anchor: HoverRect,
    ):
        if asset.source_type.is_render_source:
            self._draw_render_source_tooltip(app, asset, anchor)
            return

        if asset.media_type == MediaType.IMAGE and asset.path:
            self._draw_image_asset_tooltip(app, asset, icon, index, anchor)
        elif asset.media_type == MediaType.VIDEO and asset.path:
            self._draw_video_asset_tooltip(app, asset, icon, index, anchor)
        elif asset.media_type == MediaType.AUDIO and asset.path:
            self._draw_audio_asset_tooltip(app, asset, icon, anchor)
        else:
            title, note = self._reference_title_note(asset)
            AppHelperDraw.draw_media_icon_tooltip(
                app,
                title or asset.name,
                icon,
                note=note,
                details=build_media_ref(asset),
                anchor=anchor,
                hover_key=f"reference_media:{self.widget_name}:{asset.id}",
                hover_delay_ms=0.0,
            )

    def _draw_render_source_tooltip(self, app: "AIStudio", asset: MediaAsset, anchor: HoverRect):
        draw_virtual_source_tooltip(app, asset, _T, anchor=anchor)

    def _draw_image_asset_tooltip(
        self,
        app: "AIStudio",
        asset: MediaAsset,
        icon: int,
        index: int,
        anchor: HoverRect,
    ):
        tex = TexturePool.get_tex(icon)
        title, note = self._reference_title_note(asset)
        AppHelperDraw.draw_image_preview_tooltip(
            app,
            icon,
            title or asset.name,
            note=note,
            details=f"{build_media_ref(asset)} · {tex.width}x{tex.height}",
            button_id=f"##{self.widget_name}_media_image_preview_{index}",
            anchor=anchor,
            hover_key=f"reference_media_image:{self.widget_name}:{asset.id}",
            hover_delay_ms=0.0,
        )

    def _draw_video_asset_tooltip(
        self,
        app: "AIStudio",
        asset: MediaAsset,
        icon: int,
        index: int,
        anchor: HoverRect,
    ):
        parts: list[str] = []
        info = _get_cached_mp4_info(asset.path)
        if info:
            if info.width > 0 and info.height > 0:
                parts.append(info.resolution)
            if info.duration > 0:
                parts.append(f"{info.duration:.2f}s")
        title, note = self._reference_title_note(asset)
        details = f"{build_media_ref(asset)}{_format_meta_bracket(parts)}"
        icon = app.video_preview.get_tex_id(asset.path, icon)
        tex = self._get_asset_tex(icon)
        if tex is None:
            AppHelperDraw.draw_media_icon_tooltip(
                app,
                title or asset.name,
                icon,
                note=note,
                details=details,
                anchor=anchor,
                hover_key=f"reference_media_video:{self.widget_name}:{asset.id}",
                hover_delay_ms=0.0,
                on_selected=lambda: app.video_preview.mark_hovered(asset.path),
            )
            return

        preview_w, preview_h = calc_video_hover_preview_size(
            tex.width,
            tex.height,
            max_width=app.screen_width,
            max_height=app.screen_height,
            factor=0.8,
        )
        AppHelperDraw.draw_image_preview_tooltip(
            app,
            icon,
            title or asset.name,
            note=note,
            details=details,
            button_id=f"##{self.widget_name}_media_video_preview_{index}",
            anchor=anchor,
            preferred="BELOW",
            hover_key=f"reference_media_video:{self.widget_name}:{asset.id}",
            hover_delay_ms=0.0,
            preview_size=(preview_w, preview_h),
            on_selected=lambda: app.video_preview.mark_hovered(asset.path),
        )

    def _draw_audio_asset_tooltip(
        self,
        app: "AIStudio",
        asset: MediaAsset,
        icon: int,
        anchor: HoverRect,
    ):
        parts: list[str] = []
        info = _get_cached_audio_info(asset.path)
        if info:
            if info.duration > 0:
                parts.append(f"{info.duration:.2f}s")
            if info.sample_rate > 0:
                parts.append(f"{info.sample_rate}Hz")
        title, note = self._reference_title_note(asset)
        AppHelperDraw.draw_media_icon_tooltip(
            app,
            title or asset.name,
            icon,
            note=note,
            details=f"{build_media_ref(asset)}{_format_meta_bracket(parts)}",
            anchor=anchor,
            hover_key=f"reference_media_audio:{self.widget_name}:{asset.id}",
            hover_delay_ms=0.0,
        )
