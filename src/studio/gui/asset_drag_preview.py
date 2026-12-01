"""Own thumbnail work for one drag; no rendering runs inside UI draw calls."""

from __future__ import annotations

from pathlib import Path
import shutil
import tempfile

import bpy

from .asset_drag_payload import AssetDragPayload, asset_payload_key, iter_asset_payloads, iter_asset_leaves
from .texture import TexturePool


class AssetDragPreview:
    def __init__(self, app, payload):
        self.app = app
        self.active = True
        self.directory = None
        self.paths = {}
        self._statuses = {}
        self._resource_counts = {}
        self._history_covers: dict[tuple, tuple[tuple[str, str], ...]] = {}
        self._history_cover_images: dict[tuple, tuple[bool, ...]] = {}
        self._video_paths = [item.preview_path for item in iter_asset_leaves(payload)
                             if item.media_kind == "video" and item.preview_path
                             and item.source not in {"history", "online_history"}]
        self.items = iter_asset_payloads(payload)[:3]
        self.requested = set()
        for item in self.items:
            key = asset_payload_key(item)
            leaves = tuple(iter_asset_leaves(item))
            if item.media_kind != "group" or item.group_items:
                self._resource_counts[key] = len(leaves)
            if all(leaf.source in {"history", "online_history"} and not leaf.scene_object for leaf in leaves):
                covers = []
                for leaf in leaves[:3]:
                    cover = leaf.preview_path or (leaf.path if leaf.media_kind == "image" else "")
                    cover = bpy.path.abspath(cover) if cover else ""
                    covers.append((leaf.media_kind, cover if cover and Path(cover).is_file() else ""))
                self._history_covers[key] = tuple(covers)
                path = next((cover for _kind, cover in covers if cover), "")
                if path:
                    self.paths[key] = path
                self._statuses[key] = "ready" if path else "unavailable"
                # During a history gesture, the original may be gigabytes large.
                # Existing covers or type icons are sufficient; never import a
                # model, render a group, download or extract frames for preview.
                continue
            path = item.preview_path or (item.path if item.media_kind == "image" and not item.scene_object else "")
            if path:
                self.paths[key] = bpy.path.abspath(path)
                self._statuses[key] = "ready" if Path(self.paths[key]).is_file() else "unavailable"
                if item.media_kind == "group" and not any(leaf.source == "online_history" for leaf in iter_asset_leaves(item)):
                    self._schedule(item)
            elif any(leaf.source == "online_history" and not leaf.path for leaf in iter_asset_leaves(item)):
                self._statuses[key] = "unavailable"
            elif item.media_kind in {"model", "group"} or (item.scene_object and item.media_kind in {"image", "video"}):
                self._schedule(item)

    def _schedule(self, item):
        key = asset_payload_key(item)
        if key in self.requested or key in self._history_covers:
            return
        self.requested.add(key)
        self._statuses[key] = "loading"

        def render(context, item=item):
            if not self.active or self.app.should_exit() or self.app.is_closed():
                return
            try:
                if any(leaf.media_kind == "video" for leaf in iter_asset_leaves(item)):
                    from ...utils.asset_video_preview import video_preview_ready, prepare_video_payloads_async

                    if any(not leaf.preview_path or not video_preview_ready(leaf.preview_path)
                           for leaf in iter_asset_leaves(item) if leaf.media_kind == "video"):
                        prepare_video_payloads_async(self.app, item, render, valid=lambda: self.active,
                                                     on_error=lambda _error: self._statuses.__setitem__(key, "unavailable"))
                        return
                from ...utils.asset_transfer import (
                    model_preview_objects, source_models, materialize_drag_payload,
                    discard_materialized_payload, materialize_video_reference_payload,
                    materialize_reference_payload,
                )
                if self.directory is None:
                    self.directory = tempfile.mkdtemp(prefix="bas_drag_preview_")
                path = str(Path(self.directory) / f"{len(self.paths)}.png")
                if item.media_kind == "group":
                    from ...utils.asset_group import group_preview_path, asset_group_resource_count
                    from ...utils.asset_group_transfer import render_group_payload_preview

                    if item.group_items:
                        self._resource_counts[key] = sum(asset_group_resource_count(leaf.path) if leaf.media_kind == "group" else 1
                                                         for leaf in iter_asset_leaves(item))
                        render_group_payload_preview(context, item, path)
                    else:
                        self._resource_counts[key] = asset_group_resource_count(item.path)
                        preview = group_preview_path(item.path)
                        reference = None
                        try:
                            if not preview:
                                reference = materialize_reference_payload(context, item)
                                preview = reference.path
                            path = self._copy_preview(preview, path)
                        finally:
                            discard_materialized_payload(item, reference)
                elif item.media_kind == "model":
                    from ...utils.model_reference_render import render_model_reference
                    from ...utils.asset_group_transfer import empty_object_preview

                    if item.scene_object:
                        sources = source_models(context, item)
                        with model_preview_objects(context, sources) as objects:
                            if objects:
                                render_model_reference(context, path, objects=objects, resolution=256)
                            else:
                                empty_object_preview(context, sources[0], path)
                    elif item.model_structure == "empty":
                        empty_object_preview(context, None, path)
                    else:
                        render_model_reference(context, path, file_path=bpy.path.abspath(item.path), resolution=256)
                else:
                    resolved = (materialize_video_reference_payload(context, item) if item.media_kind == "video"
                                else materialize_drag_payload(context, item))
                    try:
                        path = self._copy_preview(resolved.path, path)
                    finally:
                        discard_materialized_payload(item, resolved)
                if self.active:
                    self.paths[key] = path
                    self._statuses[key] = "ready"
            except Exception:
                from ...logger import logger

                logger.debug("Drag thumbnail is unavailable", exc_info=True)
                self._statuses[key] = "unavailable"

        self.app.schedule_action(render)

    @staticmethod
    def _copy_preview(source: str, target: str) -> str:
        """Keep encoded bytes and their decoder suffix together in owned copies."""
        source_path = Path(source)
        suffix = source_path.suffix.lower()
        # Only scheduled preparation reads this tiny header; draw calls keep
        # using the cached result. Native formats may arrive with stale names.
        with source_path.open("rb") as handle:
            header = handle.read(12)
        if header.startswith(b"\x89PNG\r\n\x1a\n"):
            suffix = ".png"
        elif header.startswith(b"\xff\xd8\xff"):
            suffix = suffix if suffix in {".jpg", ".jpeg"} else ".jpg"
        elif header[:4] == b"RIFF" and header[8:12] == b"WEBP":
            suffix = ".webp"
        if not suffix:
            raise ValueError("Preview image has no recognized format")
        return shutil.copyfile(source, str(Path(target).with_suffix(suffix)))

    def status(self, item):
        return self._statuses.get(asset_payload_key(item), "unavailable")

    def resource_count(self, item):
        return self._resource_counts.get(asset_payload_key(item))

    @staticmethod
    def _media_icon(kind: str) -> int:
        return TexturePool.get_tex_id({
            "image": "generation/image", "video": "generation/video",
            "audio": "material_symbols/graphic_eq",
            "splat": "material_symbols/scatter_plot",
            "model": "generation/model", "group": "generation/model", "material": "generation/material",
        }.get(kind, "common/status/none"))

    def covers(self, item: AssetDragPayload) -> tuple[int, ...]:
        """Expose cached covers for a lightweight history group collage."""
        key = asset_payload_key(item)
        covers = self._history_covers.get(key)
        if covers is None:
            return (self.texture(item),)
        resolved = tuple(self._history_cover_texture(kind, path) for kind, path in covers)
        self._history_cover_images[key] = tuple(is_image for _texture, is_image in resolved)
        return tuple(texture for texture, _is_image in resolved)

    def cover_image_flags(self, item: AssetDragPayload) -> tuple[bool, ...]:
        """Type icons may use a smaller inset than actual thumbnail content."""
        return self._history_cover_images.get(asset_payload_key(item), (True,))

    @classmethod
    def _history_cover_texture(cls, kind: str, path: str) -> tuple[int, bool]:
        if path:
            texture = TexturePool.get_cached_tex_id(path)
            if texture is None:
                texture = TexturePool.get_tex_id_async(path, max_dimension=512)
            if not TexturePool.is_placeholder_tex_id(texture):
                return texture, True
        return cls._media_icon(kind), False

    def picture(self, item: AssetDragPayload) -> int:
        """The rendered thumbnail of ``item``, or 0 while none is ready; never a type icon."""
        # Called per frame while a picture lands: "ready" already means the file was written, so no disk check.
        key = asset_payload_key(item)
        path = self.paths.get(key)
        if not path or self._statuses.get(key) != "ready":
            return 0
        texture = TexturePool.get_tex_id(path)
        return 0 if TexturePool.is_placeholder_tex_id(texture) else texture

    def texture(self, item):
        key = asset_payload_key(item)
        if key in self._history_covers:
            covers = self._history_covers[key]
            resolved = tuple(self._history_cover_texture(kind, path) for kind, path in covers)
            return next((texture for texture, is_image in resolved if is_image),
                        resolved[0][0] if resolved else self._media_icon(item.media_kind))
        path = self.paths.get(key)
        if path and Path(path).is_file():
            return TexturePool.get_tex_id(path)
        icon = self._media_icon(item.media_kind)
        if item.media_kind == "video" and item.path and not item.preview_path:
            from .video_preview import VideoThumbnailCache

            return VideoThumbnailCache.get_tex_id(item.path, icon)
        return icon

    def close(self):
        self.active = False
        if self._video_paths:
            from ...utils.asset_video_preview import release_video_preview

            for path in self._video_paths:
                TexturePool.evict_file_prefixes((path,))
                release_video_preview(path)
            self._video_paths.clear()
        if self.directory:
            TexturePool.evict_file_prefixes((self.directory,))
            shutil.rmtree(self.directory, ignore_errors=True)
            self.directory = None
