"""Square preview image picker shared by the optimizer point and preset forms.

The slot shows the chosen library image or the caller's fallback. A click
picks an image file and a drop takes one image from anywhere in the studio;
either is imported into the asset library when needed. A remove badge returns
to the fallback.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import bpy
from slimgui import imgui

from .models import PresetReference
from .preset_editor import draw_close_badge, draw_cover_image
from .preset_references import import_payload, reference_texture
from ..assets.models import ManagedAsset
from ..assets.service import AssetImportBusy, AssetLibraryService
from ..core.asset_list import MediaType
from ..core.media_formats import MEDIA_FORMATS
from ..gui.app.scale import GLOBAL_SCALE
from ..gui.app.themes import get_theme
from ..gui.asset_drag import current_asset_payload, get_asset_drag
from ..gui.asset_drag_payload import AssetDragPayload, iter_asset_payloads
from ..gui.paint import draw_ellipsized_text, draw_smooth_rect, draw_smooth_rect_filled
from ..gui.tooltip import HoverRect, draw_text_tooltip
from ..ops import FileCallbackRegistry
from ...i18n import _T
from ...logger import logger

if TYPE_CHECKING:
    from ..panels.app import AIStudio


_ROUNDING = 6.0


def image_filter_glob() -> str:
    """File browser filter for the image formats the library imports."""
    suffixes = sorted(MEDIA_FORMATS.extensions(MediaType.IMAGE, capability="generation_reference"))
    return ";".join(f"*{suffix}" for suffix in suffixes) + ";" if suffixes else "*.png;*.jpg;*.jpeg;"


def accepts_image(payload: AssetDragPayload | None) -> bool:
    """Exactly one real image; groups, other media and render-only sources are refused."""
    items = iter_asset_payloads(payload)
    return len(items) == 1 and items[0].media_kind == "image" and items[0].source != "reference_virtual"


def image_asset(asset_id: str, assets: dict[str, ManagedAsset]) -> ManagedAsset | None:
    """The library image behind ``asset_id`` while it is still usable."""
    if not asset_id:
        return None
    asset = assets.get(asset_id)
    if asset is None or asset.hidden or asset.media_type != MediaType.IMAGE:
        return None
    return asset


class ImageSlot:
    """One picker per form; ``key`` names its widget and drop target."""

    def __init__(self, key: str) -> None:
        self.key = key
        # A dropped image is being imported into the asset library.
        self.importing = False

    def draw(
        self,
        app: "AIStudio",
        size: float,
        asset: ManagedAsset | None,
        fallback: int,
        editable: bool,
        on_change: Callable[[str], None],
    ) -> None:
        """Draw the slot at the cursor; ``on_change`` gets the new asset id, "" when removed."""
        theme = get_theme()
        rounding = _ROUNDING * GLOBAL_SCALE
        imgui.invisible_button(f"##{self.key}", (size, size))
        lo = imgui.get_item_rect_min()
        hi = imgui.get_item_rect_max()
        hovered = imgui.is_item_hovered()
        clicked = imgui.is_item_clicked()
        draw_list = imgui.get_window_draw_list()
        draw_smooth_rect_filled(draw_list, lo, hi, imgui.get_color_u32(theme.palette.surface), rounding,
                                target="controls")
        texture = reference_texture(asset) if asset is not None else fallback
        if texture:
            draw_cover_image(draw_list, texture, lo, hi, imgui.get_color_u32((1.0, 1.0, 1.0, 1.0)), rounding)
        if self.importing:
            draw_list.add_rect_filled(lo, hi, imgui.get_color_u32((0.0, 0.0, 0.0, 0.55)), rounding)
            text = "..."
            text_w, text_h = imgui.calc_text_size(text)
            draw_ellipsized_text(draw_list, ((lo[0] + hi[0] - text_w) * 0.5, (lo[1] + hi[1] - text_h) * 0.5),
                                 hi, text, (1.0, 1.0, 1.0, 1.0))
        border = theme.palette.accent if hovered and editable else theme.palette.border
        draw_smooth_rect(draw_list, lo, hi, imgui.get_color_u32(border), rounding, 1.0, target="controls")
        close_hovered = False
        if editable and hovered and asset is not None and not self.importing:
            close_hovered = draw_close_badge(draw_list, lo, hi)
            if close_hovered and clicked:
                on_change("")
        if editable and hovered and not self.importing:
            imgui.set_mouse_cursor(imgui.MouseCursor.HAND)
            if clicked and not close_hovered:
                self._pick(app, on_change)
        if close_hovered:
            draw_text_tooltip(app, _T("Remove image"), (), auto_width=True, anchor=HoverRect(lo, hi),
                              hover_key=f"{self.key}_remove", hover_delay_ms=0.0)
        elif hovered and editable:
            draw_text_tooltip(app, _T("Preview image"), (_T("Click to choose an image, or drag one here"),),
                              auto_width=True, anchor=HoverRect(lo, hi), hover_key=self.key)
        if editable:
            self._register_drop_target(app, lo, hi, on_change)

    def _register_drop_target(
        self, app: "AIStudio", lo: tuple[float, float], hi: tuple[float, float],
        on_change: Callable[[str], None],
    ) -> None:
        payload = current_asset_payload(app)
        if payload is None:
            return
        accepts = not self.importing and accepts_image(payload)
        label = _T("Use as preview image") if accepts else _T("Drop not supported")

        def on_drop(value: AssetDragPayload) -> bool:
            return self._drop(app, value, on_change)

        get_asset_drag(app).register_target(
            self.key, (lo[0], lo[1]), (hi[0], hi[1]), label, on_drop, accepts=accepts, priority=30,
        )

    def _pick(self, app: "AIStudio", on_change: Callable[[str], None]) -> None:
        """Open Blender's file browser for one image file."""

        def receive(paths: list[str]) -> None:
            if paths and not self.importing:
                self._import_file(app, paths[0], on_change)

        def invoke(_context: bpy.types.Context) -> None:
            callback_id = FileCallbackRegistry.register_callback(receive)
            if not callback_id:
                app.push_error_message(_T("The file picker is busy. Close it and try again."))
                return
            try:
                result = bpy.ops.bas.file_importer(
                    "INVOKE_DEFAULT", callback_id=callback_id, filter_glob=image_filter_glob(),
                )
                if not ({"RUNNING_MODAL", "FINISHED"} & set(result)):
                    raise RuntimeError("file browser did not open")
            except Exception:
                FileCallbackRegistry.unregister_callback(callback_id)
                logger.exception("Cannot open the preview image picker")
                app.push_error_message(_T("Unable to open the file browser"))

        app.schedule_action(invoke)

    def _import_file(self, app: "AIStudio", path: str, on_change: Callable[[str], None]) -> None:
        """Import a picked file into the library; known files resolve to their existing asset."""
        self.importing = True

        def finished(assets: list[ManagedAsset], error: Exception | None) -> None:
            self.importing = False
            if error is not None:
                app.push_error_message(_T("Could not add the image: {error}").format(error=str(error)))
                return
            image = next((asset for asset in assets if asset.media_type == MediaType.IMAGE), None)
            if image is None:
                app.push_error_message(_T("Could not add the image: {error}").format(error=Path(path).name))
                return
            on_change(image.id)

        try:
            AssetLibraryService.get_instance().import_files_async([path], finished)
        except AssetImportBusy as error:
            self.importing = False
            app.push_error_message(_T("Could not add the image: {error}").format(error=str(error)))

    def _drop(self, app: "AIStudio", payload: AssetDragPayload, on_change: Callable[[str], None]) -> bool:
        if self.importing or not accepts_image(payload):
            return False
        self.importing = True

        def done(references: list[PresetReference], error: Exception | None) -> None:
            self.importing = False
            if error is not None:
                app.push_error_message(_T("Could not add the image: {error}").format(error=str(error)))
                return
            image = next((reference for reference in references if reference.media_kind == "image"), None)
            if image is not None:
                on_change(image.asset_id)

        started = import_payload(app, payload, done)
        if not started:
            self.importing = False
        return started
