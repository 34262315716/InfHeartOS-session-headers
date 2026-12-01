"""Bridge prompt preset references and the managed asset library.

Presets store library asset ids only, so every dropped reference that is not
already a library asset is imported first; inserting a preset rebuilds library
drag payloads from those ids for the generation panel's reference list.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from typing import TYPE_CHECKING

import bpy

from ..assets.import_service import ImportProgress
from ..assets.models import ManagedAsset
from ..assets.service import AssetImportBusy, AssetLibraryService
from ..assets.ui import managed_file_exists
from ..core.asset_list import MediaType
from ..gui.asset_drag_payload import AssetDragPayload, iter_asset_payloads, model_structure_from_tags
from ..gui.texture import TexturePool
from ..gui.video_preview import VideoThumbnailCache
from ...logger import logger
from ...utils.asset_library_snapshot import pack_library_snapshots, snapshot_library_model
from ...utils.asset_transfer import discard_materialized_payload, materialize_drag_payload
from ...utils.asset_video_preview import prepare_video_payloads_async
from .models import PRESET_REFERENCE_KINDS, PresetReference

if TYPE_CHECKING:
    from ..panels.app import AIStudio


ReferencesDone = Callable[[list[PresetReference], Exception | None], None]


def accepts_payload(payload: AssetDragPayload | None) -> bool:
    """Single media leaves only: groups and render-only sources have no library file."""
    items = iter_asset_payloads(payload)
    return bool(items) and all(
        item.media_kind in PRESET_REFERENCE_KINDS and item.source != "reference_virtual"
        for item in items
    )


def reference_from_asset(asset: ManagedAsset) -> PresetReference | None:
    kind = asset.media_type.value
    if kind not in PRESET_REFERENCE_KINDS:
        return None
    return PresetReference(asset_id=asset.id, media_kind=kind, label=asset.display_name)


_assets_cache: tuple[tuple[int, int], dict[str, ManagedAsset]] | None = None


def library_assets() -> dict[str, ManagedAsset]:
    """Library assets by id, reloaded only when the library changes; callers must not mutate it."""
    global _assets_cache
    service = AssetLibraryService.get_instance()
    if _assets_cache is None or _assets_cache[0] != service.snapshot_token():
        assets = service.snapshot().assets
        _assets_cache = (service.snapshot_token(), assets)
    return _assets_cache[1]


def known_references(payload: AssetDragPayload) -> list[PresetReference] | None:
    """References for a drag made entirely of existing library assets, else ``None``."""
    assets = library_assets()
    references: list[PresetReference] = []
    for item in iter_asset_payloads(payload):
        asset = assets.get(item.asset_id) if item.source == "library" and item.asset_id else None
        reference = reference_from_asset(asset) if asset is not None and not asset.hidden else None
        if reference is None:
            return None
        references.append(reference)
    return references


def reference_texture(asset: ManagedAsset) -> int:
    """Preview texture of a preset reference, the focus crop for cropped images."""
    service = AssetLibraryService.get_instance()
    path = service.store.managed_path(asset)
    fallback = TexturePool.get_tex_id("media/new")
    exists = managed_file_exists(path)
    external = asset.storage_mode == "external"
    if asset.media_type == MediaType.VIDEO:
        return VideoThumbnailCache.get_tex_id(str(path), fallback) if exists or external else fallback
    if asset.media_type == MediaType.MODEL:
        preview = service.model_previews.path(asset)
        return TexturePool.get_preview_tex_id(preview) if preview else TexturePool.get_tex_id("generation/model")
    if asset.media_type == MediaType.AUDIO:
        return TexturePool.get_tex_id("media/paste")
    if asset.media_type == MediaType.IMAGE and (exists or external):
        crop = (asset.local_reference or {}).get("crop_path")
        return TexturePool.get_preview_tex_id(str(crop or path))
    return fallback


def library_payload(asset: ManagedAsset) -> AssetDragPayload:
    """The same payload the asset browser drags, focus crop included."""
    service = AssetLibraryService.get_instance()
    reference = asset.local_reference
    path = str(service.store.managed_path(asset))
    if reference and asset.media_type == MediaType.IMAGE:
        path = reference.get("crop_path") or path
    return AssetDragPayload(
        media_kind=asset.media_type.value, path=path,
        label=asset.display_name, source="library", asset_id=asset.id,
        model_structure=model_structure_from_tags(asset.tags),
        source_locations=asset.source_locations,
        local_reference=deepcopy(reference),
        preview_path=service.model_previews.path(asset) if asset.media_type == MediaType.MODEL else "",
    )


def import_payload(app: AIStudio, payload: AssetDragPayload, done: ReferencesDone) -> bool:
    """Resolve a drop into library references, importing what the library lacks.

    Returns ``False`` when nothing was started; otherwise ``done`` runs once on
    the main thread, possibly synchronously for pure library drags.
    """
    if not accepts_payload(payload):
        return False
    known = known_references(payload)
    if known is not None:
        done(known, None)
        return True

    def finished(assets: list[ManagedAsset], error: Exception | None) -> None:
        if error is not None:
            done([], error)
            return
        references = [reference for asset in assets if (reference := reference_from_asset(asset))]
        done(references, None)

    def cancelled() -> None:
        done([], None)

    def save(context: bpy.types.Context, prepared: AssetDragPayload) -> None:
        if app.is_closed() or app.should_exit():
            cancelled()
            return
        values = iter_asset_payloads(prepared)
        resolved: list[AssetDragPayload] = []

        def cleanup() -> None:
            for original, item in zip(values, resolved):
                discard_materialized_payload(original, item)

        try:
            for item in values:
                resolved.append(
                    snapshot_library_model(context, item)
                    if item.media_kind == "model" and item.scene_object
                    else materialize_drag_payload(context, item)
                )
            binary = bpy.app.binary_path

            def pack(is_cancelled: Callable[[], bool], progress: Callable[[ImportProgress], None]) -> None:
                pack_library_snapshots(tuple(resolved), binary, is_cancelled, progress)

            AssetLibraryService.get_instance().import_dragged_assets_async(
                tuple(resolved), finished, prepare=pack, release=cleanup,
            )
        except AssetImportBusy as error:
            cleanup()
            logger.warning("Preset reference import deferred: %s", error)
            done([], error)
        except Exception as error:
            cleanup()
            logger.exception("Preset reference import failed")
            done([], error)

    try:
        prepare_video_payloads_async(app, payload, save, on_error=lambda error: done([], error),
                                     on_cancel=cancelled)
    except Exception as error:
        logger.exception("Preset reference preparation failed")
        done([], error)
    return True
