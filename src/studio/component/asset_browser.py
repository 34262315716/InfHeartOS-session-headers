"""Compact asset browsing, backed by the existing library and task history."""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path
import os
import time
from typing import TYPE_CHECKING

import bpy
from slimgui import imgui

from ..assets.browser_model import (INSPECTOR_WIDTHS, SIDEBAR_WIDTHS, BrowserAsset, BrowserState, browser_inspector_width,
                                     browser_sidebar_width, masonry, project_assets)
from ..account.session_scope import SessionScope
from ..account.task_query import TaskQuery
from ..assets.collections import category_filter_options, collection_descendants
from ..assets.folders import save_folder
from ..gui.components.asset_naming import FolderForm, asset_dialog_style, draw_folder_form
from ..assets.group_ui import draw_group_expand_button
from ..assets.models import AssetCollection, AssetLibrarySnapshot, ManagedAsset
from ..assets.paths import ASSET_ROOT_ENV
from ..assets.preview_prep import Priority
from ..assets.service import AssetLibraryService
from ..agent.ui.media_metadata import MediaMetadata, MediaMetadataCache
from .asset_viewer import AssetViewer
from .theme_library import ThemeLibraryView
from .asset_inspector import AssetInspector
from .asset_filters import AssetFilters, active_filter_count
from .asset_tagging import AssetTagging
from .asset_naming import AssetNaming
from .asset_tags import AssetTags
from .asset_import import AssetBrowserImport
from .asset_lifecycle import AssetLifecycle
from ..gui.asset_filter_controls import draw_tag_switch
from ..assets.ui import draw_fallback_glyph, fallback_glyph_ids, invalidate_file_probe_cache, managed_file_exists
from ..clients.history.generation_store import generation_history_path, read_generation_records
from ..clients.history.history import StudioHistoryItem
from ..clients.history.media import heal_history_path
from ..context_menu import ContextMenuManager, MenuItem
from ..context_menu.providers.base import MenuProvider
from ..core.source_locations import result_source_locations
from ..core.media_normalize import image_dimensions, image_reference_policy
from ..core.media_colors import PALETTE_VERSION
from ..descriptors.asset_list import ASSET_CARD_BADGE_SIZE, draw_asset_card_caption, prepare_asset_type_badge
from ..gui.app.style_scopes import push_text_input
from ..gui.app.themes import get_theme
from ..gui.app.themes.const import _TRANSPARENT
from ..gui.app.themes.asset_browser import asset_browser_colors
from ..gui.asset_browser_chrome import (BROWSER_SIDEBAR_PADDING, browser_popup_surface, BrowserProperty, draw_browser_footer,
                                       draw_browser_icon_button, draw_browser_navigation, draw_browser_properties,
                                       draw_browser_button, draw_browser_toolbar, draw_browser_fold,
                                       draw_browser_marquee, browser_button_width, ESCAPE_KEY, RETURN_KEY)
from ..gui.asset_drag import asset_drag_active, asset_drag_source
from ..gui.asset_marquee import AssetMarquee
from ..gui import hover_media
from ..gui.widgets import mouse_hovering_rect
from ..gui.panel_resize import splitter_grip
from ..gui.tooltip import request_item_tooltip
from ..gui.asset_drag_payload import AssetDragPayload, bundle_asset_payloads, iter_asset_payloads
from ..gui.display_scale import ui_unit
from ..gui.media_viewport import MediaViewportState, draw_media_viewport
from ..gui.material_symbols import material_icon
from ..gui.paint import draw_ellipsized_text
from ..gui.texture import TexturePool
from ..image_edit.entry_points import open_history_document
from ..gui.video_preview import VideoThumbnailCache
from ..gui.widgets import CustomWidgets
from ..scene_actions.drop_session import DragActionSession
from ..ops import FileCallbackRegistry
from ...i18n import _T
from ...logger import logger
from ...ops.drag_splat import begin_splat_placement
from ...utils import get_pref
from ...utils.clipboard import write_clipboard_files

if TYPE_CHECKING:
    from ..panels.app import AIStudio
    from .online_generation_history import OnlineGenerationHistory


# Hover explanation for each context menu action; translated when the menu opens.
_ACTION_TIPS = {
    "preview": "Show this asset in the large viewer. Double-click, Space or Enter does the same.",
    "copy": "Copy the files so they can be pasted into a folder or another app",
    "favorite": "Add to Favorites so it is easy to find later",
    "unfavorite": "Remove from Favorites",
    "ai_tags": "Let AI look at the asset and add tags for searching",
    "ai_names": "Let AI give the asset a descriptive name",
    "move": "Move to another category",
    "parameters": "Restore this task's model and parameters to the generation panel for editing",
    "remove": "Take it out of the library. It stays in Recently removed until deleted permanently.",
    "restore": "Put the asset back into the library",
    "purge": "Delete the asset for good. This cannot be undone.",
    "image_edit": "Edit the image with AI",
    "text_edit": "Change the text in the image",
    "remove_background": "Remove the background and keep the subject",
    "upscale": "Enlarge the image and sharpen its details",
    "relink": "Point the asset to where its file has moved",
    "copy_prompt": "Copy the prompt used to generate this asset",
    "set_cover": "Use the current view as this model's cover",
    "restore_cover": "Go back to the automatically rendered cover",
    "place_splat": "Place this splat in the scene",
    "export_splat": "Save the splat file to a folder you choose",
    "folder": "Open the folder that contains this file",
}


class BrowserMenuProvider(MenuProvider):
    def __init__(self, browser: AssetBrowser) -> None:
        self.browser = browser

    def get_menu_items(self, context: tuple[str, ...], app: AIStudio) -> list[MenuItem]:
        rows = self.browser.resolve(context)
        if not rows:
            return []
        first = rows[0]
        readonly = self.browser.snapshot.read_only or self.browser.busy
        # Offered only while the asset is not the one already shown in the viewer.
        actions = [] if self.browser.state.preview == first.key else [
            ("preview", "Open in viewer", material_icon("view"), True)]
        if first.hidden:
            actions.append(("restore", "Restore", "history/restore_position", not readonly))
            actions.append(("purge", "Delete permanently", "common/actions/delete", not readonly))
        else:
            visual_tools = any(row.kind != "splat" for row in rows)
            actions.extend([
                ("unfavorite" if all(row.favorite for row in rows) else "favorite",
                 "Unfavorite" if all(row.favorite for row in rows) else "Favorite", "assets/actions/favorite", not readonly),
                *([
                    ("ai_tags", "AI tags", material_icon("image_edit_ai"), not readonly),
                    ("ai_names", "AI naming", material_icon("prompt_optimize"), not readonly),
                ] if visual_tools else []),
                ("move", "Move to category", "common/actions/open_folder", not readonly),
                ("parameters", "Restore parameters", "history/refresh", bool(first.generations)),
                ("remove", "Remove from assets", "common/actions/delete", not readonly),
            ])
        if len(rows) == 1 and first.kind == "image" and not first.hidden:
            actions.extend((key, label, icon, managed_file_exists(Path(first.path))) for key, label, icon in (
                ("image_edit", "Image Edit", material_icon("image_edit_ai")),
                ("text_edit", "Edit Text", "tools/image/edit_text"),
                ("remove_background", "Remove Background", "tools/image/remove_background"),
                ("upscale", "Upscale", material_icon("fit"))))
        if all(row.managed and row.managed.storage_mode == "external" for row in rows):
            actions.append(("relink", "Relink files", "common/actions/open_folder", not readonly))
        if first.prompt:
            actions.append(("copy_prompt", "Copy prompt", material_icon("copy"), True))
        if first.kind == "model" and not first.hidden:
            actions.extend([("set_cover", "Set current view as cover", material_icon("capture"), not readonly),
                            ("restore_cover", "Restore automatic cover", material_icon("restart"), not readonly)])
        if len(rows) == 1 and first.kind == "splat":
            exists = managed_file_exists(Path(first.path))
            if not first.hidden and not self.browser.selection_mode:
                actions.insert(1, ("place_splat", "Place in scene", "panels/sidebar/place", exists))
            actions.append(("export_splat", "Export", material_icon("download"), exists))
        actions.append(("folder", "Open Folder", "common/actions/open_folder", managed_file_exists(Path(first.path))))
        if all(row.kind != "group" for row in rows):
            # The most used action, so it heads the menu.
            label = "Copy image to clipboard" if all(row.kind == "image" for row in rows) else "Copy file to clipboard"
            actions.insert(0, ("copy", label, "context_menu/clipboard",
                               all(managed_file_exists(Path(row.path)) for row in rows)))
        copy_tip = ("Copy the image so it can be pasted into chats, image editors or folders"
                    if all(row.kind == "image" for row in rows) else _ACTION_TIPS["copy"])
        # The menu has no categories, so no category bar is drawn.
        return [MenuItem(name=key, display_name=label, icon=icon, enabled=enabled, category_color=_TRANSPARENT,
                         tooltips=[_T(copy_tip if key == "copy" else _ACTION_TIPS[key])],
                         execute=lambda keys, target, action=key: self.browser.action(action, keys))
                for key, label, icon, enabled in actions]


# Height of a picker's footer in UI units (count, destination, Cancel and Reference).
REFERENCE_FOOTER_HEIGHT = 58


class AssetBrowser:
    def __init__(self, app: AIStudio, history: OnlineGenerationHistory, *, persistent: bool = True, selection_mode: bool = False) -> None:
        self.app, self.history = app, history
        self.persistent = persistent
        self.selection_mode = selection_mode
        # Where a picker's choice goes, shown in its footer ("Agent conversation").
        self.reference_destination = ""
        self.selection_confirmed = False
        self.reference_cancelled = False
        self.confirm_label = "Reference"
        # A selection-mode picker with an owner also lets rows drag straight onto drop targets.
        self.drag_owner = ""
        self._pending_deselect = ""
        self.accepted_kinds: tuple[str, ...] = ("image", "video", "audio", "model", "splat", "group")
        self.library_settings = False
        self._cache_clear: Future[None] | None = None
        # Model rows whose background preparation was requested once they appeared.
        self._prepared_rows: set[str] = set()
        self.state = BrowserState.decode(get_pref().asset_browser_state) if persistent else BrowserState()
        if persistent:
            hover_media.PREVIEW_EDGE = float(self.state.hover_size)
        self.viewport = MediaViewportState(self.state.zoom, self.state.pan)
        self.rows: list[BrowserAsset] = []
        self.visible_rows: list[BrowserAsset] = []
        self.snapshot = AssetLibrarySnapshot()
        self._token: tuple | None = None
        self._checked_at = 0.0
        self._saved_state = ""
        self._restore_scroll = True
        self._filter_token: tuple | None = None
        self._ratios: dict[str, float] = {}
        self._menu = ContextMenuManager("##AssetBrowserMenu", BrowserMenuProvider(self))
        self._categories_open = False
        self._sources_open = False
        self.busy = False
        self.error = ""
        # Screen rectangles are also used by native interaction acceptance.
        self.card_rects: dict[str, tuple[float, float, float, float]] = {}
        self.control_rects: dict[str, tuple[float, float, float, float]] = {}
        self.preview_rect: tuple[float, float, float, float] | None = None
        self._anchor = ""
        self._marquee: AssetMarquee | None = None
        self._marquee_batch_bar = False
        self.grid_rect: tuple[float, float, float, float] | None = None
        self._preview_opened_frame = -1
        self._last_grid_scroll = 0.0
        self._scroll_direction = 1
        self._records_token: tuple | None = None
        self._records_cache: list[dict] = []
        self._history_root: Path | None = None
        self._section_counts: dict[str, int] = {}
        self._detail_token: tuple | None = None
        self._detail_checked_at = 0.0
        self._detail_path = ""
        self._detail_fields: tuple[BrowserProperty, ...] = ()
        self.themes = ThemeLibraryView(self)
        self.viewer = AssetViewer(self)
        self.inspector = AssetInspector(self)
        self.filters = AssetFilters(self)
        self.lifecycle = AssetLifecycle(self)
        self.tagging = AssetTagging(self)
        self.naming = AssetNaming(self)
        self.tags = AssetTags(self)
        self.import_job = AssetBrowserImport(self)
        self._media_info: dict[str, dict] = {}
        self._metadata = MediaMetadataCache()
        self._index_pending: dict[str, BrowserAsset] = {}
        self._index_done: set[str] = set()
        self._index_cursor = 0
        self._index_revision = 0
        self._metadata_writes: dict[str, dict] = {}
        self._metadata_flush_at = 0.0
        self._folder_context = ""
        self._folder_name = ""
        self._new_folder_smart = False
        self._folder_parent = ""
        self._folder_popup = False
        self._folder_add_popup = False
        self._folder_form = FolderForm()
        self._assign_popup = False
        self._category_options: list[tuple[str, str, int]] = []
        self._layout_token: tuple | None = None
        self._layout: tuple[list[tuple[float, float, float, float]], float] = ([], 0.0)
        self._ratio_revision = 0
        self._persist_at = 0.0

    @property
    def service(self) -> AssetLibraryService:
        return self.app.asset_library_ui.service

    @property
    def unit(self) -> float:
        return ui_unit(self.app.screen_scale)

    def _layout_owner(self) -> AssetBrowser:
        """The browser whose saved layout this one follows.

        Quick look and pickers are temporary browsers that never save their own
        state, so the inspector order they show and rearrange belongs to the
        asset library's browser.
        """
        return self if self.persistent else self.app.settings_panel._history_window.browser

    @property
    def inspector_sections(self) -> list[str]:
        return self._layout_owner().state.inspector_sections

    def save_inspector_sections(self, order: list[str]) -> None:
        owner = self._layout_owner()
        self.state.inspector_sections = owner.state.inspector_sections = order
        owner.persist()

    def persist(self, *, throttle: bool = False) -> None:
        if not self.persistent:
            return
        now = time.monotonic()
        if throttle and now - self._persist_at < .5:
            return
        self._persist_at = now
        self.state.zoom, self.state.pan = self.viewport.zoom, self.viewport.pan
        raw = self.state.encode()
        if raw != self._saved_state:
            get_pref().asset_browser_state = raw
            self._saved_state = raw

    def suspend(self) -> None:
        if self._marquee is not None:
            self.state.selected = self._marquee.finish(self.state.selected, cancel=True)
            self._marquee = None
        self.filters.finish_color()
        self.viewer.suspend()
        self.tagging.suspend()
        self.naming.suspend()
        self.flush_media_info()
        self._metadata.close()
        self._index_pending.clear()
        self._index_done.clear()
        self._index_cursor = 0
        self.persist()

    def flush_media_info(self) -> None:
        if not self._metadata_writes or self.snapshot.read_only:
            return
        values, self._metadata_writes = self._metadata_writes, {}
        store = self.service.store

        def save(_context: bpy.types.Context) -> None:
            try:
                store.set_media_info(values)
            except (KeyError, OSError, RuntimeError) as exc:
                if self.service.store is store:
                    self._metadata_writes.update(values)
                self.app.push_error_message(str(exc))

        self.app.schedule_action(save)

    def remember_media_info(self, row: BrowserAsset, metadata: MediaMetadata) -> None:
        info = dict(row.managed.media_info) if row.managed else {}
        info.update(width=metadata.width, height=metadata.height, duration=metadata.duration,
                    fps=metadata.fps, size=metadata.size_bytes,
                    modified=metadata.source_stamp[0][1] / 1e9 if metadata.source_stamp and metadata.source_stamp[0] else None,
                    colors=list(metadata.colors),
                    palette=list(metadata.palette), palette_version=PALETTE_VERSION,
                    color_source=metadata.color_source,
                    color_stamp=[list(stamp) if stamp else None for stamp in metadata.source_stamp])
        if self._media_info.get(row.path) != info:
            self._media_info[row.path] = info
            self._index_revision += 1
            if metadata.width and metadata.height:
                self._ratios[row.key] = metadata.width / metadata.height
                self._ratio_revision += 1
        if row.managed is not None and row.managed.media_info != info:
            self._metadata_writes[row.managed.id] = info

    def color_preview(self, row: BrowserAsset) -> str:
        if row.kind != "model":
            return ""
        if row.managed:
            return self.app.asset_library_ui._model_cover(row.managed, self.app) or ""
        return next((path for record in row.generations for mime, path in record.get("outputs", [])
                     if mime.startswith("image/") and Path(path).is_file()), "")

    def color_stamp(self, row: BrowserAsset) -> list:
        result = []
        for path in (row.path, self.color_preview(row)):
            try:
                stat = Path(path).stat() if path else None
                result.append([stat.st_size, stat.st_mtime_ns] if stat else None)
            except OSError:
                result.append(None)
        return result

    def index_media(self) -> None:
        """Bound scans as well as jobs; foreground thumbnails get disk priority."""
        for path, row in tuple(self._index_pending.items()):
            metadata = self._metadata.get(path, row.kind, self.color_preview(row))
            if metadata.state != "loading":
                if metadata.state == "ready":
                    self.remember_media_info(row, metadata)
                self._index_pending.pop(path)
                self._index_done.add(path)
        deadline = time.perf_counter() + .001
        scanned = 0
        while (not TexturePool.preview_loading() and len(self._index_pending) < 2
               and self._index_cursor < len(self.rows) and scanned < 4
               and time.perf_counter() < deadline):
            row = self.rows[self._index_cursor]
            self._index_cursor += 1
            scanned += 1
            if row.kind not in {"image", "video", "audio", "model"} or row.path in self._index_pending:
                continue
            if row.kind == "model" and not self.color_preview(row):
                continue
            info = self._media_info.get(row.path, row.managed.media_info if row.managed else {})
            if row.path in self._index_done and info.get("color_stamp") == self.color_stamp(row):
                continue
            if info and (row.kind == "audio" or info.get("palette_version") == PALETTE_VERSION) and info.get("color_stamp") == self.color_stamp(row):
                if self._media_info.get(row.path) != info:
                    self._media_info[row.path] = info
                    self._index_revision += 1
                if info.get("width") and info.get("height"):
                    ratio = info["width"] / info["height"]
                    if self._ratios.get(row.key) != ratio:
                        self._ratios[row.key] = ratio
                        self._ratio_revision += 1
                self._index_done.add(row.path)
                continue
            self._index_pending[row.path] = row
            self._metadata.get(row.path, row.kind, self.color_preview(row))
        now = time.monotonic()
        if (self._metadata_writes and now - self._metadata_flush_at > 3 and not self.busy and not self.snapshot.read_only
                and not AssetLibraryService.moving()):
            self._metadata_flush_at = now
            self.flush_media_info()

    def heal_history_path(self, path: str) -> str:
        """A history path saved before a history-folder move, pointed at the current folder."""
        return heal_history_path(path, self._history_root) if self._history_root is not None else path

    def refresh(self, *, force: bool = False) -> None:
        if force:
            self.lifecycle.probe.invalidate()
        now = time.monotonic()
        if not force and now - self._checked_at < .5:
            return
        self._checked_at = now
        try:
            path = generation_history_path()
            self._history_root = path.parent
            stat = path.stat() if path.exists() else None
            token = (self.service.snapshot_token(), (stat.st_mtime_ns, stat.st_size) if stat else None,
                     str(self.service.store.root))
            if not force and token == self._token:
                return
            if self._token is not None and token[2] != self._token[2]:
                self._reset_for_root()
            snapshot = self.service.snapshot()
            records_token = (str(path), token[1])
            if records_token != self._records_token:
                self._records_cache = read_generation_records()
                self._records_token = records_token
            rows = project_assets(list(snapshot.assets.values()), self._records_cache, self.service.store.root,
                                  purged_keys=tuple(snapshot.purged_generation_keys),
                                  heal_path=self.heal_history_path)
            self.snapshot, self.rows, self._token = snapshot, rows, token
            self._section_counts = {section: len(BrowserState(section=section).filter(rows))
                                    for section in ("all", "generated", "imported", "favorites", "trash")}
            self.state.reconcile(rows)
            self._index_cursor = 0
            for row in rows:
                info = row.managed.media_info if row.managed else {}
                if info.get("width") and info.get("height"):
                    ratio = info["width"] / info["height"]
                    if self._ratios.get(row.key) != ratio:
                        self._ratios[row.key] = ratio
                        self._ratio_revision += 1
            self._category_options = category_filter_options(snapshot)
            for folder in snapshot.collections.values():
                if folder.query:
                    count = len(BrowserState(category=folder.id).filter(rows, snapshot, self._media_info))
                    self._category_options = [(key, label, count if key == folder.id else value)
                                              for key, label, value in self._category_options]
            self._filter_token = None
            self.error = ""
        except (OSError, ValueError, RuntimeError) as exc:
            self.error = str(exc)
            logger.exception("Asset browser refresh failed")

    def filtered(self) -> list[BrowserAsset]:
        token = (self._token, self._index_revision, self.state.section, self.state.category,
                 tuple(self.state.query().values()), self.accepted_kinds)
        if token != self._filter_token:
            self.visible_rows = [row for row in self.state.filter(self.rows, self.snapshot, self._media_info)
                                 if row.kind in self.accepted_kinds]
            self._filter_token = token
        return self.visible_rows

    def resolve(self, keys: tuple[str, ...] | list[str]) -> list[BrowserAsset]:
        wanted = set(keys)
        return [row for row in self.rows if row.key in wanted]

    def select(self, key: str, *, ctrl: bool = False, shift: bool = False) -> None:
        if shift and self._anchor:
            keys = [row.key for row in self.filtered()]
            if self._anchor in keys and key in keys:
                a, b = sorted((keys.index(self._anchor), keys.index(key)))
                self.state.selected = keys[a:b + 1]
        elif ctrl:
            if key in self.state.selected:
                self.state.selected.remove(key)
            else:
                self.state.selected.append(key)
            self._anchor = key
        else:
            self.state.selected = [key]
            self._anchor = key
        self.persist()

    def open_preview(self, key: str) -> None:
        self.state.preview = key
        self.state.selected = [key]
        self.viewport.fit()
        self._preview_opened_frame = imgui.get_frame_count()
        self.persist()

    def open_section(self, section: str) -> None:
        """Show a sidebar section, leaving any open preview."""
        self.viewer.suspend()
        self.state.theme_key = ""
        self.state.preview = ""
        self.state.section, self.state.category, self.state.scroll = section, "all", 0
        self._restore_scroll = True

    def open_task_list(self) -> None:
        """Show the library's task list; quick look hands over to the asset library window."""
        if self.persistent:
            self.open_section("tasks")
            return
        window = self.app.settings_panel._history_window
        window.browser.open_section("tasks")
        window.open()
        self.app.asset_library_ui.finish_quick_look_drop()

    def open_category(self, category: str) -> None:
        """Show every asset of a category or folder, leaving any open preview."""
        self.viewer.suspend()
        self.state.preview = ""
        self.state.section, self.state.category, self.state.scroll = "all", category, 0
        self._restore_scroll = True

    def adjacent(self, delta: int) -> None:
        keys = [row.key for row in self.filtered()]
        if self.state.preview not in keys:
            return
        index = keys.index(self.state.preview) + delta
        if 0 <= index < len(keys):
            self.state.preview = keys[index]
            self.state.selected = [keys[index]]
            self.viewport.fit()
            self.persist()

    def payload(self, row: BrowserAsset) -> AssetDragPayload:
        if row.managed:
            return self.app.asset_library_ui.browser_payload(row.managed)
        record = row.generations[0]
        spec = record.get("spec", {})
        scope_data = record.get("scope")
        scope = SessionScope.from_dict(scope_data) if isinstance(scope_data, dict) else None
        outputs = [path for mime, path in record.get("outputs", ()) if mime.split("/", 1)[0] == row.kind]
        return AssetDragPayload(media_kind=row.kind, path=row.path, label=row.name,
            source="history", asset_id=row.key, task_id=row.task_id,
            task_identity=TaskQuery(row.task_id, scope=scope).identity,
            source_index=outputs.index(row.path) if row.path in outputs else 0,
            source_locations=result_source_locations(spec.get("source_locations", []), row.task_id))

    def freeze_payload(self, key: str) -> AssetDragPayload | None:
        keys = self.state.selected if key in self.state.selected else [key]
        rows = self.resolve(keys)
        if len(rows) > 256:
            raise ValueError("Select at most 256 assets")
        if len(rows) != len(set(keys)) or not rows:
            raise ValueError("Asset file is missing")
        if any(row.hidden or not managed_file_exists(Path(row.path)) for row in rows):
            raise ValueError("Asset file is missing")
        return bundle_asset_payloads(self.payload(row) for row in rows)

    def _managed_action(self, rows: list[BrowserAsset], apply: Callable[[tuple[str, ...]], None]) -> None:
        """Materialize only assets being managed, using the shared async importer."""
        if self.busy or self.snapshot.read_only:
            return
        pending = tuple(row for row in rows if row.managed is None)
        existing = tuple(row.managed.id for row in rows if row.managed is not None)
        if not pending:
            try:
                apply(existing)
                self.refresh(force=True)
            except Exception as exc:
                logger.exception("Asset browser management failed")
                self.app.push_error_message(str(exc))
            return
        if any(not managed_file_exists(Path(row.path)) for row in pending):
            self.app.push_error_message(_T("Asset file is missing"))
            return
        self.busy = True

        def imported(assets: list[ManagedAsset], error: Exception | None) -> None:
            self.busy = False
            if error is not None:
                self.app.push_error_message(str(error))
                return
            try:
                links: dict[str, list[str]] = {}
                for asset, row in zip(assets, pending, strict=True):
                    links.setdefault(asset.id, []).extend(row.generation_keys)
                self.service.store.link_generation_outputs(links)
                apply(tuple(dict.fromkeys((*existing, *(asset.id for asset in assets)))))
                self.refresh(force=True)
                self.persist()
            except Exception as exc:
                logger.exception("Asset browser management failed")
                self.app.push_error_message(str(exc))
        try:
            self.service.import_dragged_assets_async(tuple(self.payload(row) for row in pending), imported)
        except Exception as exc:
            self.busy = False
            self.app.push_error_message(str(exc))

    def copy_files(self, rows: list[BrowserAsset]) -> None:
        """Put the asset files on the system clipboard, like copying them in the file manager.

        A single image also carries its pixels, so it pastes into chat apps and image editors."""
        ok, error = write_clipboard_files([row.path for row in rows])
        if not ok:
            logger.warning("Could not copy assets to the clipboard: %s", error)
            self.app.push_error_message(_T("Copy to clipboard failed"))
        elif len(rows) > 1:
            self.app.push_success_message(_T("Copied {count} files").format(count=len(rows)))
        else:
            self.app.push_success_message(_T("Image copied to clipboard" if rows[0].kind == "image" else "File copied to clipboard"))

    def action(self, action: str, keys: tuple[str, ...] | list[str]) -> None:
        rows = self.resolve(keys)
        if not rows:
            return
        ui, first = self.app.asset_library_ui, rows[0]
        if action == "preview":
            self.open_preview(first.key)
        elif action == "purge":
            self.lifecycle.request_purge(tuple(row.managed.id for row in rows if row.managed and row.hidden))
        elif action == "relink":
            self.lifecycle.locate(tuple(row.managed.id for row in rows if row.managed))
        elif action in {"set_cover", "restore_cover"} and first.kind == "model":
            self.viewer.cover_action(action,first)
        elif action in {"image_edit", "remove_background", "upscale", "text_edit"} and first.kind == "image":
            open_history_document(first.path, first.task_id, self.app,
                start_matting=action == "remove_background", start_upscale=action == "upscale",
                start_text=action == "text_edit")
        elif action == "copy":
            self.copy_files(rows)
        elif action == "copy_prompt" and first.prompt:
            bpy.context.window_manager.clipboard = first.prompt
        elif action == "ai_names":
            self.naming.open(keys)
        elif action == "ai_tags":
            self.tagging.open(keys)
        elif action == "move":
            self._assign_popup = True
        elif action == "parameters" and first.generations:
            item = StudioHistoryItem.load(first.generations[0])
            if item is not None:
                self.app.client.restore_history_params(item, self.app)
        elif action == "folder":
            self.app.schedule_action(lambda _context: bpy.ops.wm.path_open(filepath=str(Path(first.path).parent)))
        elif action == "export_splat" and first.kind == "splat":
            self.app.history_panel.export_file(first.path)
        elif (action == "place_splat" and len(rows) == 1 and first.kind == "splat"
              and not first.hidden and not self.selection_mode):
            payload = self.payload(first)
            scene = self.app.context.scene

            def place(context: bpy.types.Context) -> None:
                if context.scene != scene:
                    self.app.push_warning_message(_T("The scene changed. Place the asset again."))
                    return
                if begin_splat_placement(self.app, payload):
                    if self.persistent:
                        self.app.settings_panel._history_window.close()
                    else:
                        self.app.asset_library_ui.finish_quick_look_drop()

            self.app.schedule_action(place)
        elif action == "reference":
            try:
                payload = self.freeze_payload(first.key)
                if payload is None:
                    return
                session = DragActionSession(self.app, payload)
                try:
                    if session.accepts("genesis"):
                        session.execute("genesis")
                    else:
                        self.app.push_error_message(_T(session.unavailable_reason("genesis")))
                finally:
                    session.close()
            except Exception as exc:
                logger.exception("Asset browser reference handoff failed")
                self.app.push_error_message(str(exc))
        else:
            actions: dict[str, Callable[[tuple[str, ...]], None]] = {
                "favorite": lambda ids: ui.favorite_assets(ids, True, self.app),
                "unfavorite": lambda ids: ui.favorite_assets(ids, False, self.app),
                "remove": lambda ids: ui.remove_assets(ids, self.app),
                "restore": lambda ids: ui.restore_assets(ids, self.app),
            }
            if action == "remove":
                rows = self._drop_missing_outputs(rows)
            if action in actions and rows:
                self._managed_action(rows, actions[action])

    def remove_missing_assets(self) -> None:
        """Take every listed asset whose file is gone out of the library in one step.

        Managed assets move to Recently removed like a manual removal; unmanaged
        generation outputs are dropped from browsing, as removing one does.
        """
        if self.busy or self.snapshot.read_only:
            return
        invalidate_file_probe_cache()
        self.refresh(force=True)
        missing = [row for row in self.rows if not row.hidden and not managed_file_exists(Path(row.path))]
        if not missing:
            self.app.push_success_message(_T("No invalid assets"))
            return
        ids = tuple(row.managed.id for row in missing if row.managed is not None)
        outputs = [row for row in missing if row.managed is None]
        if ids and not self.app.asset_library_ui.remove_assets(ids, self.app, notify=False):
            return
        if outputs:
            try:
                self.service.store.suppress_generation_keys(key for row in outputs for key in row.generation_keys)
            except Exception as exc:
                logger.exception("Removing invalid assets failed")
                self.app.push_error_message(str(exc))
                outputs = []
        removed = len(ids) + len(outputs)
        gone = {row.key for row in missing}
        self.state.selected = [key for key in self.state.selected if key not in gone]
        if self.state.preview in gone:
            self.viewer.close_detail()
        self.refresh(force=True)
        self.persist()
        if removed:
            self.app.push_success_message(_T("Removed {count} invalid assets").format(count=removed))

    def _drop_missing_outputs(self, rows: list[BrowserAsset]) -> list[BrowserAsset]:
        """Remove unmanaged outputs whose file is gone without importing them first."""
        if self.busy or self.snapshot.read_only:
            return rows
        missing = [row for row in rows if row.managed is None and not managed_file_exists(Path(row.path))]
        if not missing:
            return rows
        try:
            self.service.store.suppress_generation_keys(key for row in missing for key in row.generation_keys)
        except Exception as exc:
            logger.exception("Asset browser removal failed")
            self.app.push_error_message(str(exc))
            return rows
        self.refresh(force=True)
        return [row for row in rows if row not in missing]

    def _rect(self, name: str) -> None:
        lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        self.control_rects[name] = (lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1])

    def _button(self, label: str, *, width: float = 28, tone: str = "") -> bool:
        caption, _, ident = label.partition("##")
        return draw_browser_button("##" + (ident or label), caption, width * self.unit, unit=self.unit, tone=tone)

    def draw_toolbar(self, width: float) -> tuple[float, float]:
        self.control_rects.clear()
        start, unit = imgui.get_cursor_screen_pos(), self.unit
        labels = {"all": "All assets", "generated": "Generated", "imported": "Imported",
                  "favorites": "Favorites", "trash": "Recently removed", "tasks": "Tasks", "tags": "Tag management"}
        toolbar = draw_browser_toolbar("##AssetBrowserToolbar", self.state.search, width, unit=unit,
            title=labels.get(self.state.section, "All assets"), inspector=self.state.inspector,
            filtered=self.state.filters_open or bool(active_filter_count(self)), filter_count=active_filter_count(self),
            transfer_label=self.import_job.status_label(), transfer_fraction=self.import_job.fraction)
        self.control_rects.update(toolbar.controls)
        if toolbar.search_changed:
            self.state.search, self.state.scroll = toolbar.search, 0
            self._restore_scroll = True
        if toolbar.action == "filter":
            self.state.filters_open = not self.state.filters_open
        elif toolbar.action == "display":
            imgui.open_popup("##AssetBrowserDisplay")
        elif toolbar.action == "inspector":
            self.state.inspector = not self.state.inspector
        elif toolbar.action == "import":
            self.import_job.request()
        elif toolbar.action == "transfer":
            self.import_job.collapsed = not self.import_job.collapsed
        with browser_popup_surface():
            if imgui.begin_popup("##AssetBrowserDisplay"):
                try:
                    for key, label in (("masonry", "Masonry"), ("grid", "Grid")):
                        if draw_browser_button("##Layout:" + key, _T(label), 100 * unit, unit=unit,
                                               active=self.state.layout == key):
                            self.state.layout = key
                        self._rect("layout:" + key)
                        if key == "masonry":
                            imgui.same_line()
                    for attr, label, active in (("show_names", "Show names", self.state.show_names),
                                                ("show_types", "Show types", self.state.show_types),
                                                ("inspector", "Properties", self.state.inspector)):
                        if draw_browser_button("##Display:" + attr, _T(label) + ("  ✓" if active else ""),
                                               207 * unit, unit=unit, active=active):
                            setattr(self.state, attr, not active)
                        self._rect("display:" + attr)
                    imgui.text_disabled(_T("Hover preview"))
                    for index, edge in enumerate((320, 420, 560)):
                        if index:
                            imgui.same_line()
                        if draw_browser_button("##HoverSize:" + str(edge), str(edge), 64 * unit,
                                               unit=unit, active=self.state.hover_size == edge):
                            self.state.hover_size = edge
                            hover_media.PREVIEW_EDGE = float(edge)
                    imgui.separator()
                    for key, label in (("newest", "Newest first"), ("oldest", "Oldest first"), ("name", "Name")):
                        if draw_browser_button("##Sort:" + key, _T(label), 207 * unit, unit=unit, active=self.state.sort == key):
                            self.state.sort = key
                finally:
                    imgui.end_popup()
        imgui.set_cursor_screen_pos((start[0], start[1] + 49 * unit))
        return toolbar.drag

    def _sidebar(self, width: float, height: float) -> None:
        colors = asset_browser_colors()
        unit = self.unit
        imgui.push_style_color(imgui.Col.CHILD_BG, colors["sidebar"])
        # The window brand above reuses this inset to share the row column.
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (BROWSER_SIDEBAR_PADDING * unit, 0))
        # Selectable expands by half item spacing; keep its highlight inside
        # the same horizontal inset as headings and folder actions.
        imgui.push_style_var_x(imgui.StyleVar.ITEM_SPACING, 0)
        try:
            imgui.begin_child("##AssetBrowserSidebar", (width, height),
                              child_flags=imgui.ChildFlags.ALWAYS_USE_WINDOW_PADDING)
            try:
                content_width = max(1, imgui.get_content_region_avail()[0])
                for section, label, icon in (("all", "All assets", material_icon("cards")),
                        ("favorites", "Favorites", "assets/actions/favorite"),
                        ("linked", "External references", material_icon("link")),
                        ("tags", "Tag management", material_icon("image_edit_layer_new"))):
                    count = self._section_counts.get(section)
                    clicked = draw_browser_navigation("section:" + section, label, icon, count,
                        selected=self.state.section == section and self.state.category == "all",
                        width=content_width, unit=unit)
                    self._rect("section:" + section)
                    if clicked:
                        self.open_section(section)
                self._sources_open = draw_browser_fold("##AssetSources", "Sources", self._sources_open,
                                                       content_width, unit=unit)
                if self._sources_open:
                    for section, label, icon in (("generated", "Generated", material_icon("image_edit_ai")),
                            ("imported", "Imported", material_icon("image")), ("tasks", "Tasks", material_icon("tasks"))):
                        if draw_browser_navigation("section:" + section, label, icon, self._section_counts.get(section),
                                selected=self.state.section == section, width=content_width, unit=unit):
                            self.open_section(section)
                        self._rect("section:" + section)
                imgui.spacing()
                counts = {key: count for key, _label, count in self._category_options}
                if draw_browser_navigation("uncategorized", "Uncategorized", material_icon("groups"), counts.get("uncategorized", 0),
                        selected=self.state.category == "uncategorized", width=content_width, unit=unit):
                    self.open_category("uncategorized")
                self._categories_open = draw_browser_fold("##AssetCategories", "Categories", self._categories_open,
                                                         content_width, unit=unit)
                if self._categories_open:
                    for category, label, count in self._category_options:
                        if category in {"all", "uncategorized"} or category in self.snapshot.collections:
                            continue
                        if draw_browser_navigation("category:" + category, label, material_icon("groups"), count,
                                selected=self.state.category == category, width=content_width, unit=unit):
                            self.open_category(category)
                imgui.spacing()
                heading = imgui.get_cursor_screen_pos()
                imgui.text_disabled(_T("Folders"))
                imgui.set_cursor_screen_pos((heading[0] + content_width - 28 * unit, heading[1] - 4 * unit))
                if draw_browser_icon_button("##AddAssetFolder", material_icon("new"), "New folder", unit=unit):
                    self._folder_add_popup = True
                self._rect("folder:add")
                imgui.set_cursor_screen_pos((heading[0], heading[1] + 29 * unit))
                for folder in self.folder_rows():
                    depth, parent, visited = 0, folder.parent_id, {folder.id}
                    while parent in self.snapshot.collections and parent not in visited:
                        visited.add(parent)
                        depth += 1
                        parent = self.snapshot.collections[parent].parent_id
                    indent = min(depth, 5) * 9 * unit
                    imgui.set_cursor_pos_x(imgui.get_cursor_pos_x() + indent)
                    if draw_browser_navigation("category:" + folder.id, folder.name,
                            material_icon("filter" if folder.query else "groups"), counts.get(folder.id, 0),
                            selected=self.state.category == folder.id, width=max(1, content_width - indent), unit=unit):
                        self.open_category(folder.id)
                    self._rect("folder:" + folder.id)
                    if imgui.is_item_clicked(imgui.MouseButton.RIGHT):
                        self._folder_context, self._folder_name = folder.id, folder.name
                        self._folder_parent, self._folder_popup = folder.parent_id, True
                    lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
                    if not folder.query and not self.snapshot.read_only and not self.busy:
                        self.app.asset_drag.register_target("asset-folder:" + folder.id, lo, hi, folder.name,
                            lambda payload, key=folder.id: self._folder_drop(key, payload), prepare=True, priority=30)
                imgui.set_cursor_pos_y(max(imgui.get_cursor_pos_y() + 15 * unit, height - 72 * unit))
                if draw_browser_navigation("section:trash", "Recently removed", material_icon("delete"),
                        self._section_counts.get("trash"), selected=self.state.section == "trash",
                        width=content_width, unit=unit):
                    self.viewer.suspend()
                    self.state.preview = ""
                    self.state.section, self.state.category, self.state.scroll = "trash", "all", 0
                    self._restore_scroll = True
                self._rect("section:trash")
                if draw_browser_navigation("library-settings", "Library settings", material_icon("settings"), None,
                                           selected=False, width=content_width, unit=unit):
                    self.library_settings = True
            finally:
                imgui.end_child()
        finally:
            imgui.pop_style_var(2)
            imgui.pop_style_color()

    def texture(self, row: BrowserAsset, *, large: bool = False, max_dimension: int = 2048,
                priority: int = 0) -> tuple[int, bool]:
        if row.kind == "model" and row.key not in self._prepared_rows and get_pref().model_preview_quality != "low":
            # Models on screen prepare in the background, so their first preview needs no import.
            self._prepared_rows.add(row.key)
            self.service.preview_prep.request(row.path, Priority.VISIBLE)
        exists = managed_file_exists(Path(row.path))
        if row.seamless_preview:
            # A seamless texture shows as the material it makes, not as the flat tile.
            return TexturePool.get_preview_tex_id(row.seamless_preview, max_dimension=1024 if large else 512,
                                                   priority=-1 if large else priority), exists
        if row.kind == "image" and (exists or row.managed and row.managed.storage_mode == "external"):
            requested = max_dimension if large else 512
            return TexturePool.get_preview_tex_id(row.path, max_dimension=requested,
                priority=-1 if large else priority), exists
        if row.kind == "splat":
            # A cover set from the preview first, then the generation's own still, then the preview's opening
            # view (rendered once the cloud is in the library), then the picture it was made from.
            cover, is_input = row.splat_cover
            given = bool(cover) and managed_file_exists(Path(cover))
            if row.managed is not None:
                rendered, custom = self.app.asset_library_ui.splat_cover(row.managed, self.app)
                if rendered and (custom or not given or is_input):
                    cover, given = rendered, True
            if given:
                return TexturePool.get_preview_tex_id(cover, max_dimension=max_dimension if large else 512,
                                                       priority=-1 if large else priority), exists
            return TexturePool.get_tex_id(material_icon("splat")), exists
        if row.managed:
            return self.app.asset_library_ui.browser_texture(row.managed, self.app)
        fallback = TexturePool.get_tex_id("generation/" + row.kind if row.kind in {"model", "video", "audio"} else "media/new")
        if row.kind == "video" and exists:
            return VideoThumbnailCache.get_tex_id(row.path, fallback), True
        if row.kind == "model" and row.generations:
            cover = next((path for mime, path in row.generations[0].get("outputs", []) if mime.startswith("image/")), "")
            if cover and managed_file_exists(Path(cover)):
                return TexturePool.get_preview_tex_id(cover, priority=priority), exists
        return fallback, exists

    def _grid(self, width: float, height: float) -> None:
        self.card_rects.clear()
        unit = self.unit
        imgui.begin_child("##AssetBrowserGrid", (width, height))
        try:
            if self._restore_scroll:
                imgui.set_scroll_y(self.state.scroll)
                self._restore_scroll = False
            rows = self.filtered()
            available = max(1, imgui.get_content_region_avail()[0] - 5 * unit)
            layout_token = (self._filter_token, self._ratio_revision, available, self.state.thumbnail, self.state.layout, unit)
            if layout_token != self._layout_token:
                self._layout = masonry([self._ratios.get(row.key, 1) if self.state.layout == "masonry" else 1 for row in rows], available,
                                       self.state.thumbnail * unit, 9 * unit)
                self._layout_token = layout_token
            rects, total = self._layout
            start = imgui.get_cursor_screen_pos()
            scroll = imgui.get_scroll_y()
            self.grid_rect = (start[0], start[1] + scroll, available, height)
            colors = asset_browser_colors()
            draw = imgui.get_window_draw_list()
            theme = get_theme()
            glyphs = fallback_glyph_ids()
            glyph_tint = imgui.get_color_u32(colors["muted"])
            # Resolved once per frame, shared by every card of a type.
            badges = {kind: prepare_asset_type_badge(kind, 0.0, theme=theme, size=ASSET_CARD_BADGE_SIZE * unit)
                      for kind in ("image", "video", "audio", "model", "splat", "group", "material")} if self.state.show_types else {}
            if scroll != self._last_grid_scroll:
                self._scroll_direction = 1 if scroll > self._last_grid_scroll else -1
                self._last_grid_scroll = scroll
            for row, (x, y, w, h) in zip(rows, rects):
                if y + h < scroll - 20 * unit or y > scroll + height + 20 * unit:
                    ahead = (scroll + height < y < scroll + height * 2 if self._scroll_direction > 0
                             else scroll - height < y + h < scroll)
                    if row.kind == "image" and ahead:
                        TexturePool.get_preview_tex_id(row.path, priority=1)
                    continue
                imgui.push_id(row.key)
                try:
                    imgui.set_cursor_screen_pos((start[0] + x, start[1] + y))
                    tex_id, exists = self.texture(row)
                    tex = TexturePool.get_tex(tex_id)
                    if (tex is not None and not TexturePool.is_placeholder_tex_id(tex_id)
                            and exists and row.kind in {"image", "video"}):
                        ratio = tex.width / max(1, tex.height)
                        if self._ratios.get(row.key) != ratio:
                            self._ratios[row.key] = ratio
                            self._ratio_revision += 1
                    clicked = CustomWidgets.invisible_button("##Artwork", (w, h))
                    lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
                    self.card_rects[row.key] = (lo[0], lo[1], w, h)
                    hovered = imgui.is_item_hovered()
                    if (hovered and exists and self._marquee is None
                            and not self.state.preview and self.app.asset_drag.payload is None
                            and not self._menu.is_active() and not imgui.is_any_item_active()
                            and (row.kind == "video" or (row.kind == "image" and image_reference_policy(row.path).animated))):
                        self.app.video_preview.mark_hovered(row.path, muted=True)
                        tex_id = self.app.video_preview.get_tex_id(row.path, tex_id)
                        tex = TexturePool.get_tex(tex_id)
                    selected = row.key in self.state.selected
                    draw.add_rect_filled(lo, hi, imgui.get_color_u32(colors["sidebar"]), 5 * unit)
                    if tex_id in glyphs:
                        draw_fallback_glyph(draw, tex_id, lo, hi, glyph_tint)
                    elif tex is not None and not TexturePool.is_placeholder_tex_id(tex_id):
                        CustomWidgets.draw_fitted_image(draw, tex_id, lo, hi, tex.width / max(1, tex.width, tex.height),
                            tex.height / max(1, tex.width, tex.height), 5 * unit, mode="FIT")
                    recent_import = row.managed is not None and row.managed.id in self.import_job.result_ids and time.monotonic()-self.import_job.finished_at < 5
                    if selected or recent_import:
                        draw.add_rect(lo, hi, imgui.get_color_u32(colors["accent"]), 5 * unit, thickness=2 * unit)
                    draw_asset_card_caption(draw, lo, hi, row.name,
                                            badges.get("material" if row.seamless_preview else row.kind),
                                            show_name=hovered or selected or self.state.show_names, unit=unit,
                                            text_color=colors["text"])
                    if row.favorite:
                        draw.add_text((lo[0] + 7 * unit, lo[1] + 4 * unit), imgui.get_color_u32(colors["accent"]), "★")
                    if not exists:
                        draw.add_text((lo[0] + 7 * unit, lo[1] + 4 * unit), imgui.get_color_u32(colors["danger"]), _T("Missing file"))
                    # A click selects a splat as it does every asset; a double-click opens its 3D preview and
                    # "Place in scene" (menu, inspector, preview) or a drag places it.
                    if self.selection_mode and imgui.is_item_clicked(imgui.MouseButton.LEFT) and not imgui.is_mouse_double_clicked(imgui.MouseButton.LEFT):
                        io = imgui.get_io()
                        if self.drag_owner and not io.key_shift and row.key in self.state.selected:
                            # Keep the batch for a drag; a plain click still toggles it off on release.
                            self._pending_deselect = row.key
                        else:
                            self.select(row.key, ctrl=not io.key_shift, shift=io.key_shift)
                    if self._pending_deselect == row.key and imgui.is_mouse_released(imgui.MouseButton.LEFT):
                        self._pending_deselect = ""
                        if clicked and self.app.asset_drag.payload is None and row.key in self.state.selected:
                            self.select(row.key, ctrl=True)
                    elif not self.selection_mode and imgui.is_item_clicked(imgui.MouseButton.LEFT):
                        io = imgui.get_io()
                        # Keep a selected batch intact until a potential drag has frozen it.
                        if row.key not in self.state.selected or io.key_ctrl or io.key_super or io.key_shift:
                            self.select(row.key, ctrl=io.key_ctrl or io.key_super, shift=io.key_shift)
                    if hovered and imgui.is_mouse_double_clicked(imgui.MouseButton.LEFT):
                        if not self.selection_mode:
                            self.select(row.key)
                        elif row.key not in self.state.selected:
                            self.state.selected.append(row.key)
                        self.open_preview(row.key)
                    if not self.selection_mode and clicked and not (imgui.get_io().key_ctrl or imgui.get_io().key_super or imgui.get_io().key_shift):
                        self.select(row.key)
                    if not self.selection_mode and imgui.is_item_clicked(imgui.MouseButton.RIGHT):
                        if not selected:
                            self.select(row.key)
                        self._menu.request_open(tuple(self.state.selected))
                    if not row.hidden and (not self.selection_mode or self.drag_owner):
                        payload = self.payload(row)
                        asset_drag_source(self.app, payload, tex_id, source_owner=self.drag_owner or "history:online",
                            selection_on_click=False, draw_selection=False,
                            payload_factory=lambda key=row.key: self.freeze_payload(key))
                        if not self.selection_mode:
                            self.app.card_workspace.register_asset_target("asset-browser:" + row.key, payload, lo, hi,
                                label=row.name, reason="asset_browser")
                finally:
                    imgui.pop_id()
            imgui.set_cursor_screen_pos(start)
            imgui.dummy((available, max(1, total)))
            if not rows:
                imgui.set_cursor_screen_pos((start[0] + 16 * unit, start[1] + 30 * unit))
                imgui.text_disabled(_T("No assets"))
            self.state.scroll = imgui.get_scroll_y()
            self._draw_marquee(rows, rects, start)
            if (imgui.is_window_focused() and not imgui.get_io().want_text_input and not self._menu.is_active()
                    and not self.app.overlay_manager.native_popup_active and self.app.asset_drag.payload is None):
                enter = (imgui.is_key_pressed(imgui.Key.KEY_ENTER, repeat=False)
                         or imgui.is_key_pressed(imgui.Key.KEY_KEYPAD_ENTER, repeat=False))
                if self.selection_mode and enter and self.state.selected:
                    # In a picker, Enter references the selection, as its footer button says.
                    self.selection_confirmed = True
                elif (imgui.is_key_pressed(imgui.Key.KEY_SPACE, repeat=False) or enter) and self.state.selected:
                    selected = next((row.key for row in rows if row.key in self.state.selected), "")
                    if selected:
                        self.open_preview(selected)
                if (imgui.get_io().key_ctrl or imgui.get_io().key_super) and imgui.is_key_pressed(imgui.Key.KEY_A, repeat=False):
                    self.state.selected = [row.key for row in rows]
        finally:
            imgui.end_child()

    def _draw_marquee(self, rows: list[BrowserAsset], rects: list[tuple[float, float, float, float]],
                      start: tuple[float, float]) -> None:
        io, unit = imgui.get_io(), self.unit
        mx, my = io.mouse_pos
        gx, gy, width, height = self.grid_rect
        point = (mx - start[0], my - start[1])
        blocked = (self.state.preview or self._menu.is_active() or self.app.overlay_manager.native_popup_active
                   or imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP_ID) or self.app.asset_drag.payload is not None)
        if self._marquee is None:
            if (not blocked and imgui.is_mouse_clicked(imgui.MouseButton.LEFT) and not imgui.is_any_item_active()
                    and mouse_hovering_rect((gx, gy), (gx + width, gy + height))
                    and not any(x <= mx <= x + w and y <= my <= y + h for x, y, w, h in self.card_rects.values())):
                self._marquee = AssetMarquee(point, tuple(self.state.selected), io.key_shift, io.key_ctrl or io.key_super)
                self._marquee_batch_bar = len(self.state.selected) > 1
                imgui.set_window_focus()
            return
        marquee = self._marquee
        cancelled = blocked or imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False)
        if not cancelled:
            self.state.selected = marquee.select(point, [(row.key, rect) for row, rect in zip(rows, rects)], threshold=4 * unit)
            if marquee.dragged:
                left, top, right, bottom = marquee.bounds(point)
                draw = imgui.get_window_draw_list()
                lo, hi = (start[0] + left, start[1] + top), (start[0] + right, start[1] + bottom)
                draw.push_clip_rect((gx, gy), (gx + width, gy + height), True)
                draw_browser_marquee(lo, hi, unit=unit)
                draw.pop_clip_rect()
                if imgui.is_mouse_down(imgui.MouseButton.LEFT):
                    edge = 24 * unit
                    speed = (min(1, (my - gy - height + edge) / edge) if my > gy + height - edge
                             else max(-1, (my - gy - edge) / edge) if my < gy + edge else 0)
                    imgui.set_scroll_y(max(0, imgui.get_scroll_y() + speed * 480 * unit * io.delta_time))
        if cancelled or not imgui.is_mouse_down(imgui.MouseButton.LEFT):
            self.state.selected = marquee.finish(self.state.selected, cancel=cancelled)
            self._marquee = None
            self.persist()

    def _file_properties(self, row: BrowserAsset) -> tuple[BrowserProperty, ...]:
        now = time.monotonic()
        if row.path == self._detail_path and now - self._detail_checked_at < 1:
            return self._detail_fields
        self._detail_path, self._detail_checked_at = row.path, now
        try:
            path = Path(row.path)
            stat = path.stat()
            token = (row.path, stat.st_size, stat.st_mtime_ns, self._index_revision)
            if token != self._detail_token:
                fields = []
                info = self._media_info.get(row.path, row.managed.media_info if row.managed else {})
                dimensions = (info["width"], info["height"]) if info.get("width") and info.get("height") else None
                if dimensions:
                    fields.append(BrowserProperty("Dimensions", f"{dimensions[0]} × {dimensions[1]}"))
                size = float(stat.st_size)
                for suffix in ("B", "KB", "MB", "GB", "TB"):
                    if size < 1024 or suffix == "TB":
                        break
                    size /= 1024
                fields.append(BrowserProperty("Size", f"{size:.0f} {suffix}" if suffix == "B" else f"{size:.1f} {suffix}"))
                self._detail_token, self._detail_fields = token, tuple(fields)
        except OSError:
            self._detail_token, self._detail_fields = None, ()
        return self._detail_fields

    def _inspector(self, width: float, height: float) -> None:
        self.inspector.draw(width, height)

    def folder_rows(self) -> list[AssetCollection]:
        result: list[AssetCollection] = []
        visited: set[str] = set()
        def append(parent: str) -> None:
            for folder in sorted(self.snapshot.collections.values(), key=lambda row: (row.name.casefold(), row.id)):
                if folder.parent_id == parent and folder.id not in visited:
                    visited.add(folder.id)
                    result.append(folder)
                    append(folder.id)
        append("")
        result.extend(folder for folder in self.snapshot.collections.values() if folder.id not in visited)
        return [folder for folder in result if not folder.theme]

    def _folder_drop(self, collection_id: str, payload: AssetDragPayload) -> None:
        items = iter_asset_payloads(payload)
        if all(item.source == "external_file" for item in items):
            self.import_job.selected([item.path for item in items], self.app)
            self.import_job.destination = collection_id
            return
        self.import_job.start_payloads(payload, destination=collection_id)

    def register_external_import(self, lo: tuple[float, float], hi: tuple[float, float]) -> None:
        payload = self.app.asset_drag.payload
        if payload is None:
            return
        items = payload.items or (payload,)
        folder = self.snapshot.collections.get(self.state.category)
        destination = folder.name if folder is not None and not folder.query else _T("All assets")
        self.app.asset_drag.register_target("asset-browser:external-import", lo, hi,
            _T("Add to {name}").format(name=destination),
            lambda value: self.import_job.selected([item.path for item in iter_asset_payloads(value)], self.app)
                if all(item.source == "external_file" for item in iter_asset_payloads(value))
                else self.import_job.start_payloads(value),
            accepts=not self.busy and not self.snapshot.read_only and not self.service._active_job_id,
            priority=20, prepare=True)

    def _folder_popups(self) -> None:
        unit = self.unit
        with asset_dialog_style(unit):
            if self._folder_add_popup:
                imgui.open_popup("##BrowserFolderAdd")
                self._folder_add_popup = False
            if imgui.begin_popup("##BrowserFolderAdd"):
                try:
                    for smart, label in ((False, "New folder"), (True, "Save filter as smart collection")):
                        imgui.begin_disabled(self.busy or self.snapshot.read_only)
                        if draw_browser_button("##FolderAdd:" + str(smart), _T(label), 260 * unit, unit=unit,
                                icon=material_icon("image_edit_ai" if smart else "groups"), quiet=True, height=36):
                            parent = self.snapshot.collections.get(self.state.category)
                            self._folder_context, self._folder_name = "", ""
                            self._folder_parent = parent.id if parent and not parent.query else ""
                            self._new_folder_smart, self._folder_popup = smart, True
                            imgui.close_current_popup()
                        self._rect("folder:add_smart" if smart else "folder:add_regular")
                        imgui.end_disabled()
                finally:
                    imgui.end_popup()
            if self._folder_popup:
                self._folder_form = FolderForm(self._folder_name, self._folder_parent, focus=True)
                imgui.open_popup("##BrowserFolder")
                self._folder_popup = False
            viewport = imgui.get_main_viewport()
            imgui.set_next_window_size_constraints((min(320 * unit, viewport.work_size[0] - 16 * unit), 0),
                (min(320 * unit, viewport.work_size[0] - 16 * unit), max(1, viewport.work_size[1] - 16 * unit)))
            if imgui.begin_popup("##BrowserFolder"):
                try:
                    excluded = collection_descendants(self.snapshot, self._folder_context) | {self._folder_context} if self._folder_context else set()
                    def folder_path(folder: AssetCollection) -> str:
                        names, visited = [folder.name], {folder.id}
                        parent = folder.parent_id
                        while parent in self.snapshot.collections and parent not in visited:
                            visited.add(parent)
                            names.insert(0, self.snapshot.collections[parent].name)
                            parent = self.snapshot.collections[parent].parent_id
                        return _T("Asset Library") + " / " + " / ".join(names)
                    parents = (("", _T("Asset Library")), *((f.id, folder_path(f)) for f in self.folder_rows()
                               if f.id not in excluded and not f.query))
                    imgui.begin_disabled(self.busy or self.snapshot.read_only)
                    try:
                        action = draw_folder_form("folder", self._folder_form, parents, imgui.get_content_region_avail()[0],
                            unit=unit, rects=self.control_rects, editing=bool(self._folder_context), smart=self._new_folder_smart)
                    finally:
                        imgui.end_disabled()
                    if action == "cancel":
                        imgui.close_current_popup()
                    elif action:
                        try:
                            if action == "delete":
                                self.service.store.delete_collection(self._folder_context)
                                if self.state.category == self._folder_context:
                                    self.state.category = "all"
                            else:
                                save_folder(self.service.store, self._folder_form.name, self._folder_form.parent,
                                    collection_id=self._folder_context,
                                    query=self.state.query() if self._new_folder_smart and not self._folder_context else None)
                            self.refresh(force=True)
                            imgui.close_current_popup()
                        except (KeyError, ValueError, RuntimeError) as exc:
                            self._folder_form.error = str(exc)
                finally:
                    imgui.end_popup()
        if self._assign_popup:
            imgui.open_popup("##BrowserMove")
            self._assign_popup = False
        with browser_popup_surface():
            if imgui.begin_popup("##BrowserMove"):
                try:
                    for key, label, _count in category_filter_options(self.snapshot):
                        if key == "all":
                            continue
                        if imgui.selectable(_T(label) + "##Move:" + key)[0]:
                            rows = self.resolve(self.state.selected)
                            if key in self.snapshot.collections:
                                self._managed_action(rows, lambda ids, folder=key: self.service.store.assign_collection(ids, folder))
                            else:
                                self._managed_action(rows, lambda ids, category="" if key == "uncategorized" else key:
                                    self.service.store.set_assets_category(ids, category))
                finally:
                    imgui.end_popup()

    def _draw_reference_footer(self, width: float, height: float) -> None:
        """Picker footer across the window: the count and destination, Cancel and "Reference N".

        Enter confirms and Esc cancels; the buttons say so. A divider separates
        it from the library above.
        """
        unit = self.unit
        colors = asset_browser_colors()
        start = tuple(imgui.get_cursor_screen_pos())
        draw = imgui.get_window_draw_list()
        draw.add_line((start[0], start[1] + .5 * unit), (start[0] + width, start[1] + .5 * unit),
                      imgui.get_color_u32(colors["line"]), unit)
        count = len(self.state.selected)
        button_h = 38.0
        top = start[1] + (height - button_h * unit) * .5
        pad = 14 * unit
        imgui.set_cursor_screen_pos((start[0] + pad, start[1]))
        imgui.push_font(self.app.font_manager.bold_font, imgui.get_font_size())
        try:
            text = (_T("{count} selected assets").format(count=count) if count
                    else _T("Click assets to choose them"))
            text_size = imgui.calc_text_size(text)
            draw.add_text((start[0] + pad, start[1] + (height - text_size[1]) * .5),
                          imgui.get_color_u32(colors["text"] if count else colors["muted"]), text)
        finally:
            imgui.pop_font()
        if self.reference_destination:
            dest = "→ " + _T(self.reference_destination)
            dest_size = imgui.calc_text_size(dest)
            draw.add_text((start[0] + pad + text_size[0] + 12 * unit, start[1] + (height - dest_size[1]) * .5),
                          imgui.get_color_u32(colors["muted"]), dest)
        confirm = _T(self.confirm_label) if not count else _T("{label} {count}").format(
            label=_T(self.confirm_label), count=_T("{count} items").format(count=count))
        cancel = _T("Cancel")
        # Solid key caps after the labels: Esc cancels, return references (_reference_keys).
        gap = 8 * unit
        confirm_width = browser_button_width(confirm, unit=unit, key_cap=RETURN_KEY, minimum=150 * unit)
        cancel_width = browser_button_width(cancel, unit=unit, key_cap=ESCAPE_KEY, minimum=96 * unit)
        right = start[0] + width - pad
        imgui.set_cursor_screen_pos((right - confirm_width - gap - cancel_width, top))
        if draw_browser_button("##ReferenceCancel", cancel, cancel_width, unit=unit, height=button_h, radius=8,
                               key_cap=ESCAPE_KEY):
            self.reference_cancelled = True
        if imgui.is_item_hovered():
            request_item_tooltip(_T("Cancel") + "  Esc")
        self._rect("reference:cancel")
        imgui.set_cursor_screen_pos((right - confirm_width, top))
        imgui.begin_disabled(not count)
        if draw_browser_button("##ReferenceConfirm", confirm, confirm_width, unit=unit, height=button_h, radius=8,
                               tone="reference_action", key_cap=RETURN_KEY):
            self.selection_confirmed = True
        imgui.end_disabled()
        if imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
            request_item_tooltip(_T("Press Enter to reference the selected assets") if count
                                 else _T("Click assets to choose them"))
        self._rect("reference:confirm")
        imgui.set_cursor_screen_pos((start[0], start[1] + height - imgui.get_style().item_spacing[1]))
        imgui.dummy((0.0, 0.0))

    def _change_library_path(self) -> None:
        callback_id = FileCallbackRegistry.register_callback(self._select_library_path)
        if not callback_id:
            self.app.push_error_message(_T("The file picker is busy. Close it and try again."))
            return
        directory = str(self.service.store.root)

        def invoke(_context: bpy.types.Context) -> None:
            try:
                bpy.ops.bas.directory_selector("INVOKE_DEFAULT", callback_id=callback_id, directory=directory)
            except Exception:
                FileCallbackRegistry.unregister_callback(callback_id)
                logger.exception("Cannot open asset library directory selector")
                self.app.push_error_message(_T("Could not open the directory picker"))

        self.app.schedule_action(invoke)

    def _select_library_path(self, directory: str) -> None:
        if not directory.strip():
            return
        self.flush_media_info()
        try:
            AssetLibraryService.change_root(Path(directory))
        except (OSError, ValueError, RuntimeError) as error:
            self.app.push_error_message(_T(str(error)))
            return
        self.refresh(force=True)

    def _reset_for_root(self) -> None:
        """Drop state that belongs to the previous library; the root may change from settings, too."""
        self.viewer.suspend()
        self._metadata.close()
        self._metadata = MediaMetadataCache()
        self._metadata_writes.clear()
        self._index_pending.clear()
        self._index_done.clear()
        self._index_cursor = 0
        self._media_info.clear()
        self.state.selected = []
        self.state.preview = ""
        self.state.category = "all"
        self._records_token = None
        self.persist()

    def _draw_library_settings(self, width: float, height: float) -> None:
        unit = self.unit
        imgui.begin_child("##AssetLibrarySettings", (width, height))
        try:
            if draw_browser_button("##BackFromLibrarySettings", _T("Back to assets"), 150 * unit, unit=unit):
                self.library_settings = False
            imgui.spacing()
            imgui.text(_T("Library settings"))
            if self._cache_clear is not None and self._cache_clear.done():
                try:
                    self._cache_clear.result()
                    self.app.push_success_message(_T("Preview cache cleared"))
                except OSError as error:
                    self.app.push_error_message(str(error))
                self._cache_clear = None
            imgui.spacing()
            start = imgui.get_cursor_screen_pos()
            colors = asset_browser_colors()
            draw = imgui.get_window_draw_list()
            button_width = 76 * unit
            for index, (label, action) in enumerate((("Asset library path", "Change"),
                    ("Preview cache", "Clear"), ("Asset index", "Refresh"))):
                y = start[1] + index * 68 * unit
                draw.add_line((start[0], y), (start[0] + width - 10 * unit, y),
                              imgui.get_color_u32(colors["line"]))
                imgui.set_cursor_screen_pos((start[0] + 8 * unit, y + 12 * unit))
                imgui.text(_T(label))
                if index == 0:
                    draw_ellipsized_text(draw, (start[0] + 8 * unit, y + 34 * unit),
                        (start[0] + width - 14 * unit, y + 58 * unit), str(self.service.store.root),
                        colors["muted"], align=(0, .5))
                imgui.set_cursor_screen_pos((start[0] + width - button_width - 10 * unit, y + 8 * unit))
                disabled = (index == 0 and (bool(os.environ.get(ASSET_ROOT_ENV)) or self.busy or AssetLibraryService.moving())) or (index == 1 and self._cache_clear is not None)
                imgui.begin_disabled(disabled)
                clicked = draw_browser_button("##LibrarySetting:" + str(index), _T(action, "AssetLibrary"), button_width,
                                              unit=unit, tone="reference_action" if index == 0 else "")
                self._rect(("library_path", "clear_preview_cache", "refresh_asset_index")[index])
                imgui.end_disabled()
                if clicked:
                    if index == 0:
                        self._change_library_path()
                    elif index == 1:
                        prep = self.service.preview_prep
                        prep.forget()
                        self._prepared_rows.clear()

                        def clear_caches() -> None:
                            TexturePool.clear_preview_disk_cache()
                            prep.delete_directory()

                        self._cache_clear = TexturePool._executor.submit(clear_caches)
                    else:
                        self._records_token = None
                        self.service.store.load(force=True)
                        self.refresh(force=True)
                        self._index_done.clear()
                        self._index_cursor = 0
            imgui.set_cursor_screen_pos((start[0], start[1] + 204 * unit))
            get_pref().asset_large_import_warning = draw_tag_switch("##LargeImportWarning", "Large file import warning",
                get_pref().asset_large_import_warning,max(1,width-10*unit),unit=unit)
            imgui.dummy((1, 1))
        finally:
            imgui.end_child()

    def draw(self) -> None:
        self.refresh()
        self.index_media()
        self.preview_rect = None
        unit = self.unit
        start = imgui.get_cursor_screen_pos()
        width, height = imgui.get_content_region_avail()
        # A picker's footer spans the whole window below sidebar, grid and inspector.
        footer = REFERENCE_FOOTER_HEIGHT * unit if self.selection_mode else 0.0
        height = max(1.0, height - footer)
        sidebar = browser_sidebar_width(width / unit, self.state.sidebar_width) * unit
        self._sidebar(sidebar, max(1, height))
        if width >= 650 * unit:
            # The gap right of the sidebar drags its width; the accent hugs the sidebar edge.
            active, released = splitter_grip("##AssetSidebarResize", (start[0] + sidebar, start[1], 10 * unit, max(1, height)),
                                             vertical=True, unit=unit, handle=False, edge=0.0)
            if active:
                self.state.sidebar_width = min(SIDEBAR_WIDTHS[1], max(SIDEBAR_WIDTHS[0],
                                               sidebar / unit + imgui.get_io().mouse_delta[0] / unit))
            if released:
                self.persist()
        imgui.set_cursor_screen_pos((start[0] + sidebar + 10 * unit, start[1]))
        if self.state.section == "tags" and not self.library_settings:
            self.tags.draw_manager(max(1, width - sidebar - 10 * unit), max(1, height))
        elif self.state.section == "tasks" and not self.library_settings:
            imgui.begin_child("##BrowserTasks", (max(1, width - sidebar - 10 * unit), max(1, height)))
            try:
                self.history.draw(lambda value: value)
            finally:
                imgui.end_child()
        else:
            self._draw_assets(start, width, height, sidebar)
        self.history.keyboard_owned = bool(self.state.preview) or imgui.is_window_focused(imgui.FocusedFlags.CHILD_WINDOWS)
        if self.state.section != "tasks" or self.library_settings:
            # Only a live gesture captures outside the library. Preview/hover
            # are ordinary surfaces, not window-wide modal pointer ownership.
            self.history.pointer_owned = self._marquee is not None
        if self.state.section == "tasks" and self.viewer._key:
            self.viewer.suspend()
        if footer:
            imgui.set_cursor_screen_pos((start[0], start[1] + height))
            self._draw_reference_footer(width, footer)
        self._menu.draw(self.app)
        self._folder_popups()
        self.naming.draw()
        self.persist(throttle=True)

    def _draw_assets(self, start: tuple[float, float], width: float, height: float, sidebar: float = 0) -> None:
        unit = self.unit
        inspector = (browser_inspector_width(width / unit, sidebar / unit, self.state.inspector_width) * unit
                     if self.state.inspector or self.library_settings else 0)
        grid_width = max(1, width - sidebar - inspector - (20 if inspector else 10) * unit)
        if self.error:
            imgui.text_wrapped(self.error)
        grid_start = (start[0] + sidebar + 10 * unit, start[1])
        imgui.set_cursor_screen_pos(grid_start)
        central_tagging = (self.tagging.active or self.tags.active) and not inspector
        filter_height = 0 if central_tagging else self.filters.draw(grid_width)
        if self.state.section == "trash":
            if draw_browser_button("##PurgeRemovedAssets", _T("Delete selected permanently" if self.state.selected else "Empty recently removed"), min(grid_width,240*unit),unit=unit,tone="danger"):
                targets = self.resolve(self.state.selected) if self.state.selected else self.filtered()
                self.lifecycle.request_purge(tuple(row.managed.id for row in targets if row.managed and row.hidden))
            self._rect("trash:purge")
            filter_height += 36*unit
        show_batch = self._marquee_batch_bar if self._marquee is not None else len(self.state.selected) > 1
        if show_batch and not self.state.preview and not central_tagging:
            selection_y = imgui.get_cursor_screen_pos()[1]
            imgui.text_disabled(_T("{count} selected assets").format(count=len(self.state.selected)))
            imgui.same_line()
            if draw_browser_button("##ClearAssetSelection", _T("Deselect"), 70 * unit, unit=unit, height=25):
                self.state.selected.clear()
            tag_width = max(88 * unit, imgui.calc_text_size(_T("AI tags"))[0] + 32 * unit)
            name_width = max(98 * unit, imgui.calc_text_size(_T("AI naming"))[0] + 32 * unit)
            actions_width = tag_width + name_width + 8 * unit
            if grid_width < 460 * unit:
                selection_y += 31 * unit
                filter_height += 31 * unit
            imgui.set_cursor_screen_pos((grid_start[0] + max(0, grid_width - actions_width), selection_y))
            imgui.begin_disabled(self.busy or self.snapshot.read_only or self.state.section == "trash")
            if draw_browser_button("##BatchAssetTags", _T("AI tags"), tag_width, unit=unit,
                    tone="reference_action", icon=material_icon("image_edit_ai"), height=25):
                self.tagging.open(self.state.selected)
            self._rect("ai:batch")
            imgui.set_cursor_screen_pos((grid_start[0] + max(0, grid_width - name_width), selection_y))
            if draw_browser_button("##BatchAssetNames", _T("AI naming"), name_width, unit=unit,
                    icon=material_icon("prompt_optimize"), height=25):
                self.naming.open(self.state.selected)
            self._rect("naming:batch")
            imgui.end_disabled()
            filter_height += 35 * unit
        content_start = (grid_start[0], grid_start[1] + filter_height)
        content_height = max(1, height - filter_height)
        imgui.set_cursor_screen_pos(content_start)
        preview = self.resolve([self.state.preview])
        if self.library_settings and not inspector:
            self._draw_library_settings(grid_width, content_height)
        elif central_tagging:
            self._inspector(grid_width, max(1, height))
        elif preview:
            self.viewer.draw(preview[0], grid_width, content_height)
        else:
            if self.viewer._key:
                self.viewer.suspend()
            if self.selection_mode:
                # The picker's own footer (count, Cancel, Reference) spans the window below.
                self._grid(grid_width, max(1, content_height))
            else:
                self._grid(grid_width, max(1, content_height - 39 * unit))
                imgui.set_cursor_screen_pos((grid_start[0], grid_start[1] + height - 39 * unit))
                self.state.thumbnail = draw_browser_footer("##AssetBrowserSize", grid_width,
                    len(self.filtered()), self.state.thumbnail, unit=unit, selected=len(self.state.selected))
                self._rect("thumbnail")
        if inspector:
            active, released = splitter_grip("##AssetInspectorResize", (grid_start[0] + grid_width, grid_start[1],
                                             10 * unit, max(1, height)), vertical=True, unit=unit, handle=False, edge=1.0)
            if active:
                self.state.inspector_width = min(INSPECTOR_WIDTHS[1], max(INSPECTOR_WIDTHS[0],
                                                 inspector / unit - imgui.get_io().mouse_delta[0] / unit))
            if released:
                self.persist()
            imgui.set_cursor_screen_pos((grid_start[0] + grid_width + 10 * unit, grid_start[1]))
            if self.library_settings:
                self._draw_library_settings(inspector, max(1, height))
            else:
                self._inspector(inspector, max(1, height))
