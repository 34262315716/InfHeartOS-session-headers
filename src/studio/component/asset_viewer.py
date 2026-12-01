"""Central in-place details for the shared asset browser; never opens a modal."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
import uuid
import math
import time
import tempfile

import bpy
import numpy as np
from slimgui import imgui

from ..agent.ui.media_metadata import MediaMetadataCache
from ..agent.ui.media_playback import MediaPlayback
from ..gui.app.themes.asset_browser import asset_browser_colors
from ..gui.app.themes import get_theme
from ..gui.asset_browser_chrome import draw_browser_icon_button, draw_browser_button, draw_splat_asset_button
from ..gui.media_transport import TransportState, draw_media_transport, timecode
from ..gui.media_viewport import draw_media_viewport
from ..gui.model_viewport import ModelViewport
from ..gui.splat_preview import SplatPreview
from ..gui.model_view_state import ModelViewState
from ..gui.model_quality_controls import QualityRailState, draw_quality_overlay
from ..gui.preview_performance import QUALITY_LEVELS
from ..assets.preview_prep import Priority, imports_quickly
from ..assets.preview_proxy import PreviewProxy
from ..assets.ui import draw_fallback_glyph
from ..core.seamless_texture import MAP_FILES
from ...utils import get_pref
from ..gui.model_view_controls import PreviewChromeState, draw_model_preview_overlay, draw_model_cover_menu
from ..gui.model_view_layout import cover_menu_rect
from ..gui.material_symbols import material_icon
from ..gui.header_close import draw_header_close_button, HEADER_CLOSE_DISMISS_ICON
from ..gui.texture import TexturePool
from ..gui.video_preview import _create_frame_texture, _release_texture
from ..gui.paint import draw_ellipsized_text
from ..gui.widgets import CustomWidgets
from ..gui.asset_drag import asset_drag_source
from ..gui.preview_lift import PreviewLift
from ..gui.hover_media import draw_media_hover, media_from_path
from ..gui.effects_policy import media_muted, reduced_motion
from ..gui.components.filmstrip import FilmstripCell, draw_filmstrip
from ..gui.filmstrip_state import FilmstripState
from ..gui.tooltip import request_item_tooltip
from ...i18n import _T
from ...logger import logger

if TYPE_CHECKING:
    from .asset_browser import AssetBrowser
    from ..assets.browser_model import BrowserAsset
    from ..assets.models import ManagedAsset


def _material_path(row: BrowserAsset) -> str:
    """A seamless texture's colour map, beside its preview; a library copy's own file has no maps beside it."""
    return str(Path(row.seamless_preview).with_name(MAP_FILES["base_color"]))


class AssetViewer:
    def __init__(self, browser: AssetBrowser) -> None:
        self.browser = browser
        self.player = MediaPlayback(silenced=media_muted)
        self.metadata = MediaMetadataCache()
        self.model = ModelViewport()
        self.splat = SplatPreview()
        self.model_chrome = PreviewChromeState()
        self.quality_chrome = QualityRailState()
        self.splat_chrome = PreviewChromeState()
        self.splat_quality = QualityRailState()
        self.proxy = PreviewProxy()
        self._proxy_path = ""
        self._proxy_waiting = False
        self._key = ""
        self._frame_revision = -1
        self._texture: tuple[str, int] | None = None
        self._surface_size = (1.0, 1.0)
        self._original_size = (1.0, 1.0)
        self._suspended = False
        self.blank_hovered = False
        self._lift = PreviewLift()
        self._hover_key = ""
        self._hover_started = 0.0
        self.filmstrip = FilmstripState()
        self._strip_rows: list[BrowserAsset] | None = None
        self._strip_keys: tuple[str, ...] = ()
        self._drag_hidden = False
        self._resume_playing = False
        self._cover_busy = False
        # The canvas this key last drew: a model loads only once its cover is on screen.
        self._canvas_key = ""
        # Rows the user chose to import now instead of waiting for their preparation.
        self._load_now: set[str] = set()
        # Model files small enough to import in the session, by path.
        self._quick: dict[str, bool] = {}
        # The row whose preparation this opening moved to the front of the queue.
        self._open_requested = ""

    def cover_action(self, action: str, row: BrowserAsset) -> None:
        if self._cover_busy or self.browser.busy or self.browser.snapshot.read_only or row.kind not in {"model", "splat"}:
            return
        if row.kind == "splat":
            self._splat_cover_action(action, row)
            return
        browser = self.browser
        service = browser.service
        if self._key == row.key:
            settings, size = self.model.snapshot_view(self._surface_size)
        else:
            settings = ModelViewState.decode(browser.state.model_views.get(row.key, {}))
            size = (1024, 1024)
        def apply(ids: tuple[str, ...]) -> None:
            asset = service.snapshot().assets[ids[0]]
            if action == "restore_cover":
                service.model_previews.restore_automatic_cover(asset,browser.app)
                browser.refresh(force=True)
                return
            self._cover_busy = True
            source = str(service.store.managed_path(asset))
            def capture(context: bpy.types.Context) -> None:
                view = ModelViewport()
                try:
                    current = service.snapshot()
                    if service is not browser.service or current.read_only or asset.id not in current.assets:
                        raise RuntimeError("Asset library changed; open the asset again")
                    generation = view.request(source)
                    view.settings = settings
                    if view.settings.quality == "low":
                        view.settings.quality = "medium"
                    view.settings.grid = view.settings.axes = False
                    view.settings.orbit = view.settings.environment_spin = False
                    view.load(context,source,generation)
                    if view.error:
                        raise RuntimeError(view.error)
                    with tempfile.TemporaryDirectory(prefix="iho-model-cover-") as directory:
                        destination = Path(directory)/"cover.png"
                        view.save_cover(destination,size)
                        service.model_previews.set_custom_cover(asset,destination)
                    browser.refresh(force=True)
                except Exception as error:
                    logger.exception("Model cover capture failed")
                    browser.app.push_error_message(str(error))
                finally:
                    view.clear()
                    self._cover_busy = False
            browser.app.schedule_action(capture)
        browser._managed_action([row],apply)

    def _splat_cover_action(self, action: str, row: BrowserAsset) -> None:
        """The point cloud's view on screen as its cover, or back to the preview's opening view."""
        browser = self.browser
        service = browser.service
        size = self._surface_size

        def apply(ids: tuple[str, ...]) -> None:
            asset = service.snapshot().assets[ids[0]]
            if action == "restore_cover":
                service.model_previews.restore_automatic_cover(asset, browser.app)
                browser.refresh(force=True)
                return
            self._cover_busy = True

            def capture(_context: bpy.types.Context) -> None:
                try:
                    if self._key != row.key or not self.splat.loaded:
                        raise RuntimeError(_T("Show the point cloud above Low to set its cover"))
                    with tempfile.TemporaryDirectory(prefix="iho-splat-cover-") as directory:
                        destination = Path(directory) / "cover.png"
                        self.splat.save_cover(destination, size)
                        service.model_previews.set_custom_cover(asset, destination)
                    browser.refresh(force=True)
                except Exception as error:
                    logger.exception("Point cloud cover capture failed")
                    browser.app.push_error_message(str(error))
                finally:
                    self._cover_busy = False
            browser.app.schedule_action(capture)
        browser._managed_action([row], apply)

    @property
    def drag_owner(self) -> str:
        return "history:online" if self.browser.persistent else "assets:quick-look"

    def set_drag_hidden(self, hidden: bool) -> None:
        if hidden == self._drag_hidden:
            return
        self._drag_hidden = hidden
        if hidden:
            self.model.visible = False
            self.model.stats.visible(time.monotonic(), False)
            self._save_position()
            self._resume_playing = self.player.playing
            if self._resume_playing:
                self.player.pause()
        elif self._resume_playing:
            self.player.toggle()
            self._resume_playing = False

    def _drag_source(self, row: BrowserAsset, tex_id: int = 0) -> None:
        asset_drag_source(self.browser.app, self.browser.payload(row), tex_id,
            source_owner=self.drag_owner, payload_factory=lambda: self.browser.freeze_payload(row.key))

    def draw_title_source(self, row: BrowserAsset, lo: tuple[float, float],
                          size: tuple[float, float]) -> None:
        imgui.set_cursor_screen_pos(lo)
        CustomWidgets.invisible_button("##PreviewTitleSource", size)
        self.browser._rect("preview:title")
        hovered = imgui.is_item_hovered()
        colors = asset_browser_colors()
        draw_ellipsized_text(imgui.get_window_draw_list(), lo, (lo[0] + size[0], lo[1] + size[1]),
            row.name, colors["text"] if not hovered or get_theme().name == "neon" else colors["accent"], align=(0, .5))
        self._drag_source(row)
        if hovered:
            request_item_tooltip(_T("Drag to reuse"))

    def _canvas_lift(self, row: BrowserAsset, tex_id: int, *, on_asset: bool) -> None:
        io, lift, app = imgui.get_io(), self._lift, self.browser.app
        now = imgui.get_time()
        holding = app.asset_drag.payload is not None and app.asset_drag.source_owner == self.drag_owner
        if not holding and lift.update(now=now, point=tuple(io.mouse_pos), pressed=imgui.is_item_clicked(imgui.MouseButton.LEFT),
                down=imgui.is_mouse_down(imgui.MouseButton.LEFT), eligible=on_asset,
                cancel=not imgui.is_item_active() or app.asset_drag.blocked or app.asset_drag.payload is not None
                    or imgui.is_key_down(imgui.Key.KEY_ESCAPE) or imgui.is_mouse_down(imgui.MouseButton.RIGHT),
                unit=self.browser.unit):
            try:
                payload = self.browser.freeze_payload(row.key)
                if payload is not None:
                    app.asset_drag.begin(payload, tex_id, source_owner=self.drag_owner, require_movement=True)
            except ValueError as error:
                app.push_error_message(_T(str(error)))
        progress = lift.progress(now)
        if progress and lift.origin is not None and not app.asset_drag.history_source_hidden(self.drag_owner):
            draw, unit = imgui.get_window_draw_list(), self.browser.unit
            points = [(lift.origin[0] + math.cos(i / 32 * math.tau - math.pi / 2) * 16 * unit,
                       lift.origin[1] + math.sin(i / 32 * math.tau - math.pi / 2) * 16 * unit)
                      for i in range(int(progress * 32) + 1)]
            for a, b in zip(points, points[1:]):
                draw.add_line(a, b, imgui.get_color_u32(asset_browser_colors()["accent"]), 2 * unit)

    def _save_position(self) -> None:
        shown = self.model if self.model.path else self.splat if self.splat.path else None
        if self._key and shown is not None:
            views = self.browser.state.model_views
            views.pop(self._key, None)
            views[self._key] = shown.settings.encode()
            # Performance is a machine-wide preference, never asset state.
            views[self._key].pop("quality")
            while len(views) > 128:
                views.pop(next(iter(views)))
        if self._key and self.player.path:
            positions = self.browser.state.playback_positions
            positions.pop(self._key, None)
            positions[self._key] = self.player.position
            while len(positions) > 128:
                positions.pop(next(iter(positions)))

    def suspend(self, *, keep_recent: bool = False) -> None:
        """Stop the shown asset; ``keep_recent`` parks its model for a quick return."""
        self.browser.service.model_previews.cover_only_owners.discard(id(self))
        self.proxy.cancel()
        self.proxy = PreviewProxy()
        self._proxy_path = ""
        self._proxy_waiting = False
        self._lift.reset()
        self.filmstrip.release()
        self._hover_key = ""
        self._drag_hidden = self._resume_playing = False
        self._save_position()
        self.player.close()
        self.metadata.close()
        if keep_recent:
            self.model.park()
        else:
            self.model.clear()
        self.splat.clear()
        self._release_frame()
        self._key = self._canvas_key = self._open_requested = ""
        self._suspended = True

    def _release_frame(self) -> None:
        if self._texture is not None:
            _release_texture(*self._texture)
            self._texture = None
        self._frame_revision = -1

    def close_detail(self) -> None:
        self.suspend(keep_recent=True)
        self.browser.state.preview = ""
        self.browser._restore_scroll = True
        self.browser.persist()

    def activate(self, row: BrowserAsset) -> None:
        if self._key == row.key:
            return
        self.suspend(keep_recent=True)
        self._suspended = False
        self._key = row.key
        state = self.browser.state
        if row.kind in {"video", "audio"}:
            self.player.set_volume(state.volume)
            self.player.set_rate(state.playback_rate)
            self.player.loop = state.loop
            self.player.open(row.path, row.kind, position=state.playback_positions.get(row.key, 0))
            # Video previews start immediately, including restored details.
            if row.kind == "audio":
                self.player.pause()
        elif row.kind == "splat":
            # Points from the file with the model preview's camera and tiers (``gui/splat_preview.py``);
            # placing imports the cloud.
            self.splat.request(row.path)
            saved = state.model_views.get(row.key)
            self.splat.settings = ModelViewState.decode({**(saved or {}), "quality": get_pref().model_preview_quality})
            self.splat_quality = QualityRailState()
        elif row.seamless_preview:
            # A seamless texture opens on preview shapes in the model viewport: no import or preparation.
            # Its shapes are light, so the Low tier's 2D cover never stands in for them on open.
            quality = get_pref().model_preview_quality
            quality = "medium" if quality == "low" else quality
            self.model.request(_material_path(row), restore=True)
            saved = state.model_views.get(row.key)
            self.model.settings = ModelViewState.decode({**(saved or {}), "quality": quality})
            self.model.dynamic_resolution = get_pref().model_preview_dynamic_resolution
            self.model.loading = False
            self.quality_chrome = QualityRailState()
            self._ensure_model(row)
        elif row.kind == "model":
            preferences = get_pref()
            self.model.request(row.path, restore=preferences.model_preview_quality != "low")
            saved = state.model_views.get(row.key)
            self.model.settings = ModelViewState.decode({**(saved or {}), "quality": preferences.model_preview_quality})
            self.model.dynamic_resolution = preferences.model_preview_dynamic_resolution
            self.model.loading = False
            if self.model.settings.quality == "low":
                self.browser.service.model_previews.cover_only_owners.add(id(self))
            self.quality_chrome = QualityRailState()
            self._ensure_model(row)

    def _has_cover(self, row: BrowserAsset) -> bool:
        """A real cover image exists, not only the generic model icon."""
        if row.managed is not None:
            return bool(self.browser.service.model_previews.path(row.managed))
        return any(mime.startswith("image/") for record in row.generations[:1] for mime, _path in record.get("outputs", []))

    def _ensure_material(self, row: BrowserAsset) -> None:
        """Build the texture's preview shapes once its canvas is on screen; the tier stays as chosen."""
        model = self.model
        if model.settings.quality == "low" or model.loading or model.error or model._scene is not None:
            return
        if self._canvas_key != row.key:
            return
        generation, path = model._generation, _material_path(row)
        model.loading = True
        def load(context: bpy.types.Context) -> None:
            if self._key != row.key or self._suspended or self._drag_hidden:
                if generation == model._generation:
                    model.loading = False
                return
            model.load(context, path, generation)
        self.browser.app.schedule_action(load)

    def _ensure_model(self, row: BrowserAsset) -> None:
        if row.seamless_preview:
            self._ensure_material(row)
            return
        model = self.model
        preferences = get_pref()
        model.dynamic_resolution = preferences.model_preview_dynamic_resolution
        if not self._proxy_waiting and model.settings.quality != preferences.model_preview_quality:
            model.apply_quality(preferences.model_preview_quality)
        owners = self.browser.service.model_previews.cover_only_owners
        owners.add(id(self)) if model.settings.quality == "low" else owners.discard(id(self))
        if model.settings.quality == "low" or model.loading or model.error or model._scene is not None:
            return
        if self._canvas_key != row.key:
            # Import blocks Blender; let the cover reach the screen first.
            return
        prep = self.browser.service.preview_prep
        prepared = None if self._proxy_path else prep.lookup(row.path)
        if prepared is None and not self._proxy_path and row.key not in self._load_now:
            if row.path not in self._quick:
                self._quick[row.path] = imports_quickly(Path(row.path))
            if self._quick[row.path]:
                # Faster to import now than to wait; the preparation still serves later opens.
                prep.request(row.path, Priority.BACKGROUND)
            elif self._open_requested == row.key:
                if prep.state(row.path) in {"queued", "running"}:
                    return
                # The preparation ended without a usable result: import in the session.
            elif prep.state(row.path) != "failed" and prep.request(row.path, Priority.OPEN):
                # A large model waits for its preparation, moved to the front, with the cover on screen.
                self._open_requested = row.key
                return
        generation, path, proxy = model._generation, row.path, self._proxy_path
        model.loading = True
        def load(context: bpy.types.Context) -> None:
            if self._key != row.key or self._suspended or self._drag_hidden:
                if generation == model._generation:
                    model.loading = False
                return
            model.load(context, path, generation, preview_path=proxy, prepared=prepared)
        self.browser.app.schedule_action(load)

    def _preparing(self, row: BrowserAsset) -> bool:
        """The model waits for its background preparation (and may be imported now instead)."""
        model = self.model
        return (model._scene is None and not model.loading and not model.error and not self._proxy_path
                and row.key not in self._load_now and model.settings.quality != "low"
                and self.browser.service.preview_prep.state(row.path) in {"queued", "running"})

    def _splat_quality(self, quality: str) -> None:
        """The point cloud's tier is the model preview's: one machine-wide preference."""
        self.splat.settings.apply_quality(quality, explicit=True)
        get_pref().model_preview_quality = quality
        self._save_position()
        self.browser.persist()

    def _quality(self, row: BrowserAsset, quality: str) -> None:
        self._proxy_waiting = False
        self.model.apply_quality(quality, explicit=True)
        owners = self.browser.service.model_previews.cover_only_owners
        owners.add(id(self)) if quality == "low" else owners.discard(id(self))
        self.browser.service.model_previews.allow_automatic = quality != "low"
        get_pref().model_preview_quality = quality
        self._ensure_model(row)
        self._save_position()
        self.browser.persist()

    def _proxy_tick(self, row: BrowserAsset) -> None:
        progress = self.proxy.progress
        if progress.state == "ready" and progress.path != self._proxy_path:
            saved = self.model.settings.encode()
            self.model.request(row.path, fresh=True)
            self.model.settings = ModelViewState.decode(saved)
            self._proxy_path = progress.path
            self.model.loading = False
            quality = get_pref().model_preview_quality
            if self._proxy_waiting and quality == "low":
                quality = "medium"
            self._quality(row, quality)
        elif progress.state == "failed" and self.model.error != progress.error:
            self.model.error = progress.error

    def _proxy_action(self, row: BrowserAsset) -> None:
        if self.proxy.progress.state == "running":
            self.proxy.cancel()
            return
        self._proxy_waiting = True
        saved = self.model.settings.encode()
        self.model.request(row.path, fresh=True)
        self.model.settings = ModelViewState.decode(saved)
        self.model.apply_quality("low")
        self.browser.service.model_previews.cover_only_owners.add(id(self))
        self._proxy_path = ""
        self.proxy.start(row.path, self.browser.service.store.root / "cache" / "preview_proxies", bpy.app.binary_path)


    def _frame_texture(self) -> int | None:
        player = self.player
        if player.frame is None:
            return None
        if self._frame_revision != player.frame_revision:
            self._release_frame()
            key = f"asset-viewer:{id(self)}:{player.frame_revision}"
            tex = _create_frame_texture(key, player.frame)
            self._texture = (key, tex)
            self._frame_revision = player.frame_revision
        return self._texture[1]

    def capture_frame(self, *, reference: bool = False) -> None:
        browser, player = self.browser, self.player
        rows = browser.resolve([browser.state.preview])
        if not rows or player.frame is None or browser.busy or browser.snapshot.read_only:
            return
        source, position = rows[0], player.position
        frame = player.frame
        # Freeze pixels and time before asynchronous materialization changes selection.
        rgba = frame.data.copy()
        path = browser.service.store.root / "captures" / f"{uuid.uuid4().hex}.png"
        def source_ready(ids: tuple[str, ...]) -> None:
            source_id = ids[0]
            browser.busy = True

            def save(context: bpy.types.Context) -> None:
                image = None
                try:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    height, width = rgba.shape[:2]
                    image = bpy.data.images.new("InfHeart Video Frame", width=width, height=height, alpha=True)
                    image.pixels.foreach_set(np.flipud(rgba).astype(np.float32).ravel() / 255.0)
                    image.filepath_raw, image.file_format = str(path), "PNG"
                    image.save()

                    def imported(assets: list[ManagedAsset], error: Exception | None) -> None:
                        browser.busy = False
                        try:
                            if error is not None:
                                raise error
                            asset = assets[0]
                            browser.service.store.link_derivative(asset.id, source_id, position)
                            browser.refresh(force=True)
                            row = next(value for value in browser.rows if value.managed and value.managed.id == asset.id)
                            browser.state.selected = [row.key]
                            browser.persist()
                            if reference:
                                browser.action("reference", [row.key])
                        except Exception as exc:
                            logger.exception("Asset frame import failed")
                            browser.app.push_error_message(str(exc))
                        finally:
                            path.unlink(missing_ok=True)
                    browser.service.import_files_async([str(path)], imported)
                except Exception as exc:
                    browser.busy = False
                    path.unlink(missing_ok=True)
                    logger.exception("Asset frame capture failed")
                    browser.app.push_error_message(str(exc))
                finally:
                    if image is not None:
                        bpy.data.images.remove(image)
            browser.app.schedule_action(save)
        browser._managed_action([source], source_ready)

    def _audio(self, row: BrowserAsset, size: tuple[float, float]) -> None:
        browser = self.browser
        metadata = self.metadata.get(row.path, row.kind)
        lo = imgui.get_cursor_screen_pos()
        CustomWidgets.invisible_button("##AudioWaveform", size)
        hi = (lo[0] + size[0], lo[1] + size[1])
        draw, colors = imgui.get_window_draw_list(), asset_browser_colors()
        draw.add_rect_filled(lo, hi, imgui.get_color_u32(colors["bg"]))
        mid = lo[1] + size[1] * .5
        if metadata.waveform:
            step = size[0] / len(metadata.waveform)
            for index, amplitude in enumerate(metadata.waveform):
                x = lo[0] + (index + .5) * step
                h = max(1.0, amplitude * min(size[1] * .35, 160 * browser.unit))
                active = index / len(metadata.waveform) <= self.player.position / max(.001, self.player.duration)
                draw.add_line((x, mid - h), (x, mid + h), imgui.get_color_u32(colors["accent"] if active else colors["muted"]), max(1, step * .55))
        else:
            draw.add_line((lo[0], mid), (hi[0], mid), imgui.get_color_u32(colors["muted"]))
            label = _T("Loading" if metadata.state == "loading" else "Audio")
            draw_ellipsized_text(draw, (lo[0], mid - 50 * browser.unit), (hi[0], mid - 20 * browser.unit), label, colors["muted"], align=(.5, .5))
        if imgui.is_item_clicked(imgui.MouseButton.LEFT) and self.player.duration:
            self.player.seek(max(0, min(1, (imgui.get_io().mouse_pos[0] - lo[0]) / max(1, size[0]))) * self.player.duration)

    def _draw_splat(self, row: BrowserAsset, tex_id: int, size: tuple[float, float], canvas_lo: tuple[float, float],
                    splat_icon: int, placeholder: bool, had_popup: bool, compact: bool) -> None:
        """A point cloud with the model preview's chrome: the live points (or the cover at Low), the dock, rails,
        counts, cover menu and quality tiers; holding the cloud drags it into the scene."""
        browser, unit, colors = self.browser, self.browser.unit, asset_browser_colors()
        splat, state = self.splat, self.splat.settings
        low = state.quality == "low"
        tex = TexturePool.get_tex(tex_id)
        has_cover = not placeholder and tex is not None
        if low:
            splat.stats.active = False
            if has_cover:
                draw_media_viewport("##AssetSplatCover", tex_id, (tex.width, tex.height), size, browser.viewport)
            else:
                CustomWidgets.invisible_button("##AssetSplatCover", size)
        else:
            splat.draw("##AssetSplatView", size, schedule=browser.app.schedule_action,
                       visible=browser.app.host_window_active, input_enabled=not had_popup,
                       pace=browser.app.timer_pacing.request)
        canvas = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        canvas_hovered = imgui.is_item_hovered()
        mx, my = imgui.get_io().mouse_pos
        point = (mx - canvas_lo[0], my - canvas_lo[1])
        on_asset = False
        if canvas_hovered and imgui.is_mouse_clicked(imgui.MouseButton.LEFT):
            on_asset = low or not splat.background_at(point, size)
        self._canvas_key = row.key
        self._canvas_lift(row, tex_id, on_asset=on_asset)
        if compact and canvas_hovered and (imgui.is_mouse_clicked(imgui.MouseButton.LEFT)
                                           or imgui.is_mouse_released(imgui.MouseButton.LEFT)):
            if low and has_cover:
                ix, iy, iw, ih = browser.viewport.image_rect(size, (tex.width, tex.height))
                self.blank_hovered = not (ix <= point[0] <= ix + iw and iy <= point[1] <= iy + ih)
            elif not low:
                self.blank_hovered = splat.background_at(point, size)
        if splat.error:
            imgui.set_cursor_screen_pos((canvas_lo[0] + 16 * unit, canvas_lo[1] + 16 * unit))
            imgui.text_wrapped(_T(splat.error))
        elif (low and not has_cover) or (not low and not splat.loaded):
            draw_fallback_glyph(imgui.get_window_draw_list(), splat_icon, *canvas, imgui.get_color_u32(colors["muted"]))
        if not low:
            draw_model_preview_overlay("AssetSplatOverlay", state, canvas_lo, size, chrome=self.splat_chrome, unit=unit,
                                       texture=tex_id if has_cover else 0, rects=browser.control_rects,
                                       points=(splat.total, splat.shown))
        cover = cover_menu_rect(size, unit)
        cover_action = draw_model_cover_menu("AssetSplatCoverMenu", (canvas_lo[0] + cover[0], canvas_lo[1] + cover[1]),
                                             unit=unit, rects=browser.control_rects,
                                             enabled=not self._cover_busy and not browser.busy and not browser.snapshot.read_only)
        if cover_action:
            self.cover_action(cover_action, row)
        quality = draw_quality_overlay("AssetSplatQuality", state.quality, splat.stats, self.splat_quality, canvas_lo,
                                       size, unit=unit, rects=browser.control_rects, loading=splat.loading, motion=False)
        if quality in QUALITY_LEVELS:
            self._splat_quality(quality)

    def draw(self, row: BrowserAsset, width: float, height: float, *, compact: bool = False) -> None:
        browser, unit = self.browser, self.browser.unit
        self.blank_hovered = False
        had_popup = imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP_ID)
        self.activate(row)
        self.player.tick()
        self._save_position()
        imgui.begin_child("##AssetBrowserDetail", (width, height), window_flags=imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE)
        try:
            start = imgui.get_cursor_screen_pos()
            colors = asset_browser_colors()
            header_height = 0 if compact else 36 * unit
            if not compact:
                closed = (draw_browser_icon_button("##PreviewClose", material_icon("back"), "Back", unit=unit)
                          if browser.persistent else draw_header_close_button("##PreviewClose", 28 * unit, icon=HEADER_CLOSE_DISMISS_ICON))
                if closed:
                    self.close_detail()
                browser._rect("preview:close")
                imgui.same_line()
                title = imgui.get_cursor_screen_pos()
                self.draw_title_source(row, title, (max(1, start[0] + width - 90 * unit - title[0]), 32 * unit))
                imgui.set_cursor_screen_pos((start[0] + width - 80 * unit, start[1]))
                for delta, icon, label in ((-1, "back", "Previous"), (1, "forward", "Next")):
                    if draw_browser_icon_button("##DetailAdjacent" + str(delta), material_icon(icon), label,
                                                unit=unit, size=(36, 32), icon_size=24):
                        browser.adjacent(delta)
                    browser._rect("preview:previous" if delta < 0 else "preview:next")
                    if delta < 0:
                        imgui.same_line()
            imgui.set_cursor_screen_pos((start[0], start[1] + header_height))
            is_media = row.kind in {"video", "audio"}
            # A seamless texture is shown like a model: on preview shapes, without image controls.
            material = bool(row.seamless_preview)
            shaped = row.kind == "model" or material
            controls_height = ((148 if width - 2 * unit < 430 * unit else 108) if is_media else 58 if shaped else 96) * unit
            if compact:
                controls_height = (controls_height if is_media else 40 * unit if row.kind == "image" and not material
                                   else 0) + 58 * unit
            splat_action = wrap_splat = False
            splat_width = 0.0
            if row.kind == "splat":
                gap_x, gap_y = imgui.get_style().item_spacing
                splat_action = not (browser.selection_mode or row.hidden)
                if splat_action:
                    splat_width = imgui.calc_text_size(_T("Place in scene"))[0] + 40 * unit
                    wrap_splat = width - 2 * unit < 88 * unit + gap_x + splat_width
                # Reserve the filmstrip and the actual number of action rows.
                controls_height = (56 + 28) * unit + 2 * gap_y
                if wrap_splat:
                    controls_height += 28 * unit + gap_y
            size = (max(1, width - 2 * unit), max(1, height - header_height - controls_height))
            self._surface_size = size
            metadata = self.metadata.get(row.path, row.kind) if row.kind in {"image", "video", "audio"} else None
            if metadata is not None and metadata.state == "ready":
                browser.remember_media_info(row, metadata)
            # Decode original pixels on zoom, keeping the normal fitted preview small.
            detail_dimension = 2048
            if row.kind == "image" and metadata is not None and browser.viewport.zoom > 1:
                detail_dimension = max(2048, min(8192, max(metadata.width, metadata.height)))
            tex_id, exists = browser.texture(row, large=True, max_dimension=detail_dimension)
            if row.kind == "video":
                tex_id = self._frame_texture() or tex_id
            splat_icon = TexturePool.get_tex_id(material_icon("splat")) if row.kind == "splat" else 0
            splat_placeholder = bool(splat_icon and (
                tex_id == splat_icon or TexturePool.is_placeholder_tex_id(tex_id)
            ))
            tex = TexturePool.get_tex(tex_id)
            if shaped:
                if not material:
                    self._proxy_tick(row)
                self._ensure_model(row)
                low = self.model.settings.quality == "low"
                canvas_lo = (start[0], start[1] + header_height)
                if low:
                    self.model.stats.active = False
                    if tex is not None:
                        draw_media_viewport("##AssetModelCover", tex_id, (tex.width, tex.height), size, browser.viewport)
                    else:
                        CustomWidgets.invisible_button("##AssetModelCover", size)
                else:
                    self.model.draw("##AssetModelView", size, schedule=browser.app.schedule_action,
                                    visible=browser.app.host_window_active, input_enabled=not had_popup,
                                    pace=browser.app.timer_pacing.request)
                    if not self.model.has_frame and tex is not None and (material or self._has_cover(row)):
                        # The cover holds the canvas while the model loads.
                        CustomWidgets.draw_fitted_image(imgui.get_window_draw_list(), tex_id, canvas_lo,
                            (canvas_lo[0] + size[0], canvas_lo[1] + size[1]),
                            tex.width / max(1, tex.width, tex.height), tex.height / max(1, tex.width, tex.height),
                            0, mode="FIT")
                self._canvas_key = row.key
                canvas_hovered = imgui.is_item_hovered()
                on_asset = False
                if canvas_hovered and imgui.is_mouse_clicked(imgui.MouseButton.LEFT):
                    mx, my = imgui.get_io().mouse_pos
                    on_asset = low or not self.model.background_at((mx - canvas_lo[0], my - canvas_lo[1]), size)
                self._canvas_lift(row, tex_id, on_asset=on_asset)
                if not low:
                    loaded = self.model.loaded
                    draw_model_preview_overlay("AssetModelOverlay", self.model.settings, canvas_lo, size,
                        chrome=self.model_chrome, unit=unit, triangles=self.model.triangles if loaded else None,
                        vertices=self.model.vertices if loaded else None, texture=tex_id, rects=browser.control_rects,
                        material=material)
                if not material:
                    cover = cover_menu_rect(size, unit)
                    cover_action = draw_model_cover_menu("AssetModelCoverMenu",
                        (canvas_lo[0] + cover[0], canvas_lo[1] + cover[1]), unit=unit,
                        enabled=not self._cover_busy and not browser.busy and not browser.snapshot.read_only,
                        rects=browser.control_rects)
                    if cover_action:
                        self.cover_action(cover_action,row)
                if (compact and canvas_hovered and
                        (imgui.is_mouse_clicked(imgui.MouseButton.LEFT) or imgui.is_mouse_released(imgui.MouseButton.LEFT))):
                    mx, my = imgui.get_io().mouse_pos
                    if low and tex is not None:
                        ix, iy, iw, ih = browser.viewport.image_rect(size, (tex.width, tex.height))
                        self.blank_hovered = not (canvas_lo[0] + ix <= mx <= canvas_lo[0] + ix + iw
                            and canvas_lo[1] + iy <= my <= canvas_lo[1] + iy + ih)
                    elif not low:
                        self.blank_hovered = self.model.background_at((mx - canvas_lo[0], my - canvas_lo[1]), size)
                progress = self.proxy.progress
                proxy_label = ("" if material else "Cancel proxy generation" if progress.state == "running"
                               else "Generate lightweight preview" if not self._proxy_path else "")
                state = self.model.settings
                self.model.stats.customized = state.orbit != (state.quality in {"high", "ultra"}) or state.environment_spin != (state.quality == "ultra")
                action = draw_quality_overlay("AssetModelQuality", state.quality, self.model.stats, self.quality_chrome,
                    canvas_lo, size, unit=unit, rects=browser.control_rects,
                    loading=self.model.loading or not low and not self.model.has_frame and not self.model.error,
                    preparing=not material and self._preparing(row), proxy_status=proxy_label,
                    dynamic_resolution=self.model.dynamic_resolution)
                if action == "proxy":
                    self._proxy_action(row)
                elif action == "load_now":
                    self._load_now.add(row.key)
                elif action == "dynamic_resolution":
                    preferences = get_pref()
                    preferences.model_preview_dynamic_resolution = not preferences.model_preview_dynamic_resolution
                    self.model.dynamic_resolution = preferences.model_preview_dynamic_resolution
                elif action:
                    self._quality(row, action)
                if low and not material and row.managed is not None and not browser.service.model_previews.path(row.managed):
                    imgui.set_cursor_screen_pos((canvas_lo[0] + 12 * unit, canvas_lo[1] + size[1] - 40 * unit))
                    imgui.begin_child("##GenerateCoverAction", (180 * unit, 36 * unit), window_flags=imgui.WindowFlags.NO_SCROLLBAR)
                    try:
                        if draw_browser_button("##GenerateCover", _T("Generate cover"), 170 * unit, unit=unit):
                            browser.service.model_previews.request(row.managed, browser.app, force=True)
                    finally:
                        imgui.end_child()
                if self.model.error or progress.state == "running":
                    imgui.set_cursor_screen_pos((canvas_lo[0] + 70 * unit, canvas_lo[1] + 54 * unit))
                    imgui.text_wrapped(_T(self.model.error or progress.phase))
            elif row.kind == "audio":
                self._audio(row, size)
            elif row.kind == "splat" and exists:
                self._draw_splat(row, tex_id, size, (start[0], start[1] + header_height), splat_icon,
                                 splat_placeholder, had_popup, compact)
            elif splat_placeholder and exists:
                CustomWidgets.invisible_button("##SplatPlaceholder", size)
                draw_fallback_glyph(imgui.get_window_draw_list(), splat_icon, imgui.get_item_rect_min(),
                                    imgui.get_item_rect_max(), imgui.get_color_u32(colors["muted"]))
            elif tex is not None and exists:
                self._original_size = (metadata.width, metadata.height) if metadata and metadata.width and metadata.height else (tex.width, tex.height)
                draw_media_viewport("##AssetLargeImage", tex_id, self._original_size, size, browser.viewport, checker=browser.state.checker)
                ix, iy, iw, ih = browser.viewport.image_rect(size, self._original_size)
                mx, my = imgui.get_io().mouse_pos
                self.blank_hovered = imgui.is_item_hovered() and not (
                    start[0] + ix <= mx <= start[0] + ix + iw
                    and start[1] + header_height + iy <= my <= start[1] + header_height + iy + ih)
                self._canvas_lift(row, tex_id, on_asset=imgui.is_item_hovered() and not self.blank_hovered)
            else:
                CustomWidgets.invisible_button("##MissingAsset", size)
                draw_ellipsized_text(imgui.get_window_draw_list(), (start[0], start[1] + 45 * unit),
                    (start[0] + width, start[1] + 85 * unit), _T("Missing file"), colors["muted"], align=(.5, .5))
            browser.preview_rect = (start[0], start[1] + header_height, *size)
            # A model's and a point cloud's right button pans; their menus live elsewhere.
            if not shaped and row.kind != "splat" and not browser.app.asset_drag.history_cancel_owned and imgui.is_item_clicked(imgui.MouseButton.RIGHT):
                browser._menu.request_open((row.key,))
            imgui.set_cursor_screen_pos((start[0], start[1] + header_height + size[1] + 4 * unit))
            if is_media:
                state = TransportState(self.player.playing, self.player.position, self.player.duration,
                    self.player.volume, self.player.rate, self.player.loop, row.kind == "video", self.player.loading, self.player.error,
                    self.player.silenced)
                for event in draw_media_transport("AssetPlayer", state, size[0], unit=unit, rects=browser.control_rects,
                        capture_ready=self.player.frame is not None and not browser.busy and not browser.snapshot.read_only):
                    if event.kind == "toggle":
                        self.player.toggle()
                    elif event.kind == "seek":
                        self.player.seek(event.value)
                    elif event.kind == "step":
                        self.player.step(int(event.value))
                    elif event.kind == "volume":
                        self.player.set_volume(event.value)
                        browser.state.volume = event.value
                    elif event.kind == "rate":
                        self.player.set_rate(event.value)
                        browser.state.playback_rate = event.value
                    elif event.kind == "loop":
                        self.player.loop = browser.state.loop = bool(event.value)
                    elif event.kind in {"capture", "reference"}:
                        self.capture_frame(reference=event.kind == "reference")
                if self.player.error:
                    imgui.text_colored(colors["danger"], _T(self.player.error))
            elif not shaped:
                if row.kind != "splat":
                    if browser._button(_T("Fit") + "##PreviewFit", width=48):
                        browser.viewport.fit()
                    browser._rect("preview:fit")
                if row.kind == "splat":
                    imgui.begin_disabled(not exists)
                    export = draw_browser_button("##ExportSplat", _T("Export"), 88 * unit, unit=unit)
                    imgui.end_disabled()
                    if export:
                        browser.action("export_splat", (row.key,))
                    browser._rect("preview:export")
                    if splat_action:
                        if not wrap_splat:
                            imgui.same_line()
                        if draw_splat_asset_button("##PreviewPlaceSplat", min(splat_width, size[0]), unit=unit, enabled=exists):
                            browser.action("place_splat", (row.key,))
                        browser._rect("preview:splat_action")
                if row.kind == "image":
                    imgui.same_line()
                    if browser._button("1:1##ActualPixels", width=42):
                        browser.viewport.actual_size(size, self._original_size, pixel_scale=browser.app.screen_scale)
                    browser._rect("preview:actual")
                    imgui.same_line()
                    if draw_browser_button("##Checker", _T("Transparency"), 78 * unit, unit=unit, active=browser.state.checker):
                        browser.state.checker = not browser.state.checker
                    imgui.same_line()
                    scale = (min(size[0] / max(1, self._original_size[0]), size[1] / max(1, self._original_size[1]))
                             * browser.viewport.zoom * browser.app.screen_scale)
                    imgui.text_disabled(f"{scale * 100:.0f}%")
            # Neighbors live in the center region; the sidebar and inspector remain stable.
            imgui.set_cursor_screen_pos((start[0], start[1] + height - 56 * unit))
            neighbors = browser.filtered()
            if neighbors is not self._strip_rows:
                self._strip_rows = neighbors
                self._strip_keys = tuple(item.key for item in neighbors)
            browser.control_rects = {key: rect for key, rect in browser.control_rects.items() if not key.startswith("neighbor:")}
            hover_key = ""

            def draw_neighbor(cell: FilmstripCell) -> None:
                nonlocal hover_key
                neighbor = neighbors[cell.index]
                lo, hi = cell.minimum, cell.maximum
                neighbor_id, available = browser.texture(neighbor)
                texture = TexturePool.get_tex(neighbor_id)
                draw = imgui.get_window_draw_list()
                if texture is not None and available:
                    CustomWidgets.draw_fitted_image(draw, neighbor_id, lo, hi,
                        texture.width / max(1, texture.width, texture.height),
                        texture.height / max(1, texture.width, texture.height), 4 * unit, mode="FIT")
                browser._rect("neighbor:" + neighbor.key)
                if cell.asset_drag_allowed:
                    self._drag_source(neighbor, neighbor_id)
                if cell.preview_allowed:
                    hover_key = neighbor.key
                    now = imgui.get_time()
                    if self._hover_key != neighbor.key:
                        self._hover_key, self._hover_started = neighbor.key, now
                    reveal = 1.0 if reduced_motion() else min(1, max(0, (now - self._hover_started - .22) / .15))
                    reveal = reveal * reveal * (3 - 2 * reveal)
                    if now - self._hover_started >= .22:
                        large_id, _ = browser.texture(neighbor, large=True, max_dimension=1024)
                        hover_id = large_id or neighbor_id
                        if TexturePool.get_tex(hover_id) is not None:
                            draw_media_hover(browser.app, media_from_path(neighbor.path, title=neighbor.name,
                                kind=neighbor.kind, key="neighbor:" + neighbor.key), tex_id=hover_id,
                                edge=286 * unit, preferred="ABOVE", delay_ms=0, reveal=reveal, follow_pointer=False)

            result = draw_filmstrip("##PreviewFilmstrip", self._strip_keys, row.key, width,
                self.filmstrip, draw_neighbor, unit=unit,
                blocked=browser.app.asset_drag.payload is not None or browser._menu.is_active()
                    or browser.app.overlay_manager.native_popup_active)
            browser.control_rects["preview:filmstrip"] = (start[0], start[1] + height - 56 * unit, width, 56 * unit)
            for index in result.preload:
                browser.texture(neighbors[index], priority=1)
            if result.selected is not None:
                browser.open_preview(neighbors[result.selected].key)
            if not hover_key:
                self._hover_key = ""
            if (not compact and not had_popup and not browser.app.asset_drag.history_cancel_owned
                    and not imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP_ID)
                    and not imgui.get_io().want_text_input and not browser._menu.is_active()
                    and not browser.app.overlay_manager.native_popup_active
                    and imgui.get_frame_count() != browser._preview_opened_frame):
                if imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
                    self.close_detail()
                elif imgui.is_window_focused(imgui.FocusedFlags.ROOT_AND_CHILD_WINDOWS) and imgui.is_key_pressed(imgui.Key.KEY_SPACE, repeat=False):
                    self.player.toggle() if is_media else self.close_detail()
                if imgui.is_window_focused(imgui.FocusedFlags.ROOT_AND_CHILD_WINDOWS) and imgui.is_key_pressed(imgui.Key.KEY_LEFT_ARROW, repeat=False):
                    self.player.seek(self.player.position - 5) if is_media else browser.adjacent(-1)
                if imgui.is_window_focused(imgui.FocusedFlags.ROOT_AND_CHILD_WINDOWS) and imgui.is_key_pressed(imgui.Key.KEY_RIGHT_ARROW, repeat=False):
                    self.player.seek(self.player.position + 5) if is_media else browser.adjacent(1)
        finally:
            imgui.end_child()
