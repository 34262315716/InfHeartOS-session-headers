"""Existing library actions presented with the shared asset context menu."""

from __future__ import annotations

from typing import TYPE_CHECKING

import bpy

from .base import MenuProvider
from ..core import MenuItem
from ...assets.models import AssetLibrarySnapshot
from ...assets.service import AssetLibraryService
from ...assets.ui import managed_file_exists
from ...core.asset_list import MediaType
from ...gui.app.themes import get_theme

if TYPE_CHECKING:
    from ...panels.app import AIStudio


class _LibraryMenuProvider(MenuProvider):
    """Keep an open menu from cloning the whole library on every frame."""

    def __init__(self) -> None:
        self._snapshot_service: AssetLibraryService | None = None
        self._snapshot_store = None
        self._snapshot_token: tuple[int, int] | None = None
        self._snapshot_cached: AssetLibrarySnapshot | None = None

    def _library_snapshot(self) -> tuple[AssetLibraryService, AssetLibrarySnapshot]:
        service = AssetLibraryService.get_instance()
        token = service.snapshot_token()
        if (service is not self._snapshot_service or service.store is not self._snapshot_store
                or token != self._snapshot_token or self._snapshot_cached is None):
            self._snapshot_cached = service.snapshot()
            self._snapshot_service = service
            self._snapshot_store = service.store
            self._snapshot_token = token
        return service, self._snapshot_cached


class BenchAssetMenuProvider(_LibraryMenuProvider):
    def get_menu_items(self, context: str, app: "AIStudio") -> list[MenuItem]:
        service, snapshot = self._library_snapshot()
        asset = snapshot.assets.get(context)
        if asset is None or asset.hidden:
            return []
        color = get_theme().palette.accent
        path = service.store.managed_path(asset)
        items = [
            MenuItem(
                name="favorite", display_name="Unfavorite" if asset.favorite else "Favorite",
                icon="assets/actions/favorite", category="Basic", category_color=color,
                enabled=not snapshot.read_only,
                execute=lambda asset_id, target: target.asset_library_ui.favorite_assets(
                    (asset_id,), not asset.favorite, target),
            ),
            MenuItem(
                name="edit", display_name="Edit", icon="assets/actions/edit",
                category="Basic", category_color=color, enabled=not snapshot.read_only,
                execute=lambda asset_id, target: target.asset_library_ui.request_edit_asset(asset_id),
            ),
            MenuItem(
                name="move", display_name="Move to category", icon="common/actions/open_folder",
                category="Basic", category_color=color, enabled=not snapshot.read_only,
                execute=lambda asset_id, target: target.asset_library_ui.request_move_assets((asset_id,)),
            ),
            MenuItem(
                name="open_folder", display_name="Open Folder",
                icon="common/actions/open_folder", category="Basic", category_color=color,
                enabled=managed_file_exists(path),
                execute=lambda _asset_id, target: target.schedule_action(
                    lambda _context: bpy.ops.wm.path_open(filepath=str(path.parent)),
                ),
            ),
        ]
        if asset.media_type == MediaType.MODEL:
            items.append(MenuItem(
                name="thumbnail", display_name="Regenerate thumbnail", icon="history/refresh",
                category="Basic", category_color=color,
                enabled=managed_file_exists(path) and not snapshot.read_only,
                execute=lambda _asset_id, target: service.model_previews.request(asset, target, force=True),
            ))
        elif asset.media_type == MediaType.SPLAT:
            items.append(MenuItem(
                name="export", display_name="Export", icon="material_symbols/download",
                category="Basic", category_color=color, enabled=managed_file_exists(path),
                execute=lambda _asset_id, target: target.history_panel.export_file(str(path)),
            ))
        items.append(MenuItem(
            name="remove", display_name="Remove from assets", icon="common/actions/delete",
            category="Basic", category_color=color, enabled=not snapshot.read_only,
            execute=lambda asset_id, target: target.asset_library_ui.remove_assets((asset_id,), target),
        ))
        return items


class BenchControlsMenuProvider(_LibraryMenuProvider):
    """Small bench menus use the same rows as asset context actions."""

    def get_menu_items(self, context: str | tuple[str, ...], app: "AIStudio") -> list[MenuItem]:
        palette = get_theme().palette
        if isinstance(context, tuple):
            _service, snapshot = self._library_snapshot()
            enabled = bool(context) and not snapshot.read_only
            return [
                MenuItem(
                    name="favorite_selected", display_name="Favorite selected",
                    icon="assets/actions/favorite", category_color=palette.accent, enabled=enabled,
                    execute=lambda ids, target: target.asset_library_ui.favorite_assets(ids, True, target),
                ),
                MenuItem(
                    name="unfavorite_selected", display_name="Unfavorite selected",
                    icon="assets/actions/favorite", category_color=palette.accent, enabled=enabled,
                    execute=lambda ids, target: target.asset_library_ui.favorite_assets(ids, False, target),
                ),
                MenuItem(
                    name="move_selected", display_name="Move to category",
                    icon="common/actions/open_folder", category_color=palette.accent, enabled=enabled,
                    execute=lambda ids, target: target.asset_library_ui.request_move_assets(ids),
                ),
            ]
        if context == "library":
            return [MenuItem(
                name="manage_assets", display_name="Manage assets",
                icon="assets/actions/edit", category_color=palette.accent,
                execute=lambda _context, target: target.asset_library_ui.request_manager(),
            ), MenuItem(
                name="removed_assets", display_name="Recently removed",
                icon="common/actions/delete", category_color=palette.accent,
                execute=lambda _context, target: target.asset_library_ui.request_removed_assets(),
            )]
        if context == "bench_more":
            _service, snapshot = self._library_snapshot()
            items = [MenuItem(
                name="remove_invalid", display_name="Remove invalid assets",
                icon="common/actions/delete", category_color=palette.accent, enabled=not snapshot.read_only,
                execute=lambda _context, target: target.history_panel.remove_invalid_assets(),
            )]
            if app.history_panel._content_view == "history":
                items.append(MenuItem(
                    name="remove_failed", display_name="Remove failed assets",
                    icon="common/actions/delete", category_color=palette.accent,
                    execute=lambda _context, target: target.history_panel.remove_failed_assets(),
                ))
            return items
        panel = app.history_panel
        return [MenuItem(
            name=f"mode_{value}", display_name=label,
            icon="common/status/check_success" if panel.toggle == value else icon,
            category_color=palette.accent if panel.toggle == value else palette.text_muted,
        ) for value, label, icon in (
            (0, "Place", "panels/sidebar/place"),
            (1, "Replace", "panels/sidebar/replace"),
            (2, "Copy", "panels/sidebar/copy"),
        )]

    def on_item_clicked(self, item: MenuItem, context: str | tuple[str, ...], app: "AIStudio") -> None:
        if context == "mode":
            panel = app.history_panel
            multi_select = panel._asset_multi_select if panel._content_view == "assets" else panel._viewer.multi_select_mode
            if not multi_select and item.name in {"mode_0", "mode_1", "mode_2"}:
                panel.toggle = int(item.name[-1])
            return
        super().on_item_clicked(item, context, app)
