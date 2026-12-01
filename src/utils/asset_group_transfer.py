"""Blender materialization and preview of portable mixed resource groups."""

from dataclasses import replace
import math
from pathlib import Path
import shutil
import tempfile

import bpy
from mathutils import Matrix, Vector

from .asset_group import asset_group_members, inspect_asset_group, write_asset_group


def scene_asset_matrix(context, payload):
    from .asset_transfer import _source_object, _object_image, _contains_instances

    if not payload.scene_object:
        return None
    obj = _source_object(context, payload)
    if payload.scene_objects or payload.media_kind == "group" or payload.source == "scene_empty" or (
        _contains_instances(obj)
    ):
        return Matrix.Translation(obj.matrix_world.translation)
    if payload.source == "scene_image_empty":
        image = _object_image(obj)
        width, height = image.size
        longest = max(width, height, 1)
        side = obj.empty_display_size
        ox, oy = obj.empty_image_offset
        offset = Vector(((ox + 0.5) * width / longest * side, oy * height / longest * side, 0))
        return obj.matrix_world @ Matrix.Translation(offset) @ Matrix.Rotation(-math.pi / 2, 4, "X") @ Matrix.Scale(side, 4)
    return obj.matrix_world.copy()


def _prepared_members(context, payload, *, preview_only=False):
    from .asset_transfer import (
        materialize_drag_payload, materialize_video_reference_payload,
        discard_materialized_payload, _source_object,
    )

    values = tuple(payload.group_items)
    prepared, owned = [], []
    anchor = scene_asset_matrix(context, payload) if payload.scene_object else None
    if anchor is None:
        first_matrix = next((matrix for item in values if (matrix := scene_asset_matrix(context, item)) is not None), None)
        anchor = Matrix.Translation(first_matrix.translation) if first_matrix is not None else Matrix.Identity(4)
    inverse = anchor.inverted_safe()
    try:
        for item in values:
            nested = None
            if preview_only and item.media_kind == "group" and item.group_items:
                nested, child_owned = _prepared_members(context, item, preview_only=True)
                owned.extend(child_owned)
                resolved = item
            else:
                resolved = materialize_drag_payload(context, item)
                owned.append((item, resolved))
            preview = resolved.preview_path or item.preview_path
            if item.media_kind == "video":
                still = materialize_video_reference_payload(context, item)
                owned.append((item, still))
                preview = still.path
            elif item.media_kind == "image":
                preview = resolved.path
            matrix = scene_asset_matrix(context, item)
            prepared.append({
                "media_kind": item.media_kind, "path": resolved.path, "label": item.label, "source": item.source,
                "preview_path": preview, "matrix": [list(row) for row in inverse @ matrix] if matrix is not None else None,
                "parent": -1, "video_time": item.video_time, "video_frame": item.video_frame,
                "model_structure": item.model_structure or ("empty" if item.source == "scene_empty" else ""),
                "source_locations": getattr(resolved, "source_locations", ()) or getattr(item, "source_locations", ()),
            })
            if nested is not None:
                prepared[-1]["members"] = nested
        return prepared, owned
    except Exception:
        for original, resolved in reversed(owned):
            discard_materialized_payload(original, resolved)
        raise


def _write_pixels(path, pixels):
    from array import array

    height, width = pixels.shape[:2]
    image = bpy.data.images.new("BAS Group Preview", width=width, height=height, alpha=True)
    try:
        image.pixels.foreach_set(array("f", pixels.ravel()))
        image.filepath_raw = str(path)
        image.file_format = "PNG"
        image.save()
    finally:
        bpy.data.images.remove(image)


def empty_object_preview(context, obj, output_path, resolution=256):
    """A distinct transform-marker cover; never used as visual source content."""
    import numpy as np

    side = int(resolution)
    pixels = np.empty((side, side, 4), dtype=np.float32)
    pixels[:] = (0.055, 0.065, 0.085, 1.0)
    for value in range(side // 8, side, max(1, side // 8)):
        pixels[value:value + 1, :, :3] = 0.11
        pixels[:, value:value + 1, :3] = 0.11
    center = np.array((side * 0.5, side * 0.47))
    directions = ((0.34, -0.17), (-0.27, -0.24), (0.0, 0.36))
    colors = ((0.95, 0.15, 0.12, 1), (0.25, 0.85, 0.24, 1), (0.2, 0.5, 1.0, 1))
    thickness = max(2, side // 85)
    for direction, color in zip(directions, colors):
        end = center + np.array(direction) * side
        for step in np.linspace(0, 1, side):
            x, y = (center + (end - center) * step).astype(int)
            pixels[max(0, y - thickness):y + thickness + 1, max(0, x - thickness):x + thickness + 1] = color
        x, y = end.astype(int)
        radius = max(4, side // 24)
        pixels[y - radius:y + radius, x - radius:x + radius] = color
    x, y = center.astype(int)
    radius = max(4, side // 32)
    pixels[y - radius:y + radius, x - radius:x + radius] = (0.85, 0.9, 1.0, 1)
    _write_pixels(output_path, pixels)
    return str(output_path)


def _compose_contact_sheet(context, members, output_path, resolution, *, allow_empty):
    import numpy as np
    from .asset_transfer import _snapshot_model_reference, AssetTransferError
    from .asset_group import group_preview_path

    side = max(32, int(resolution))
    columns = math.ceil(math.sqrt(len(members)))
    rows = math.ceil(len(members) / columns)
    cell_w, cell_h = max(1, side // columns), max(1, side // rows)
    pixels = np.zeros((side, side, 4), dtype=np.float32)
    pixels[:] = (0.035, 0.04, 0.05, 1)
    visible = 0
    with tempfile.TemporaryDirectory(prefix="bas_group_contact_") as directory:
        for index, item in enumerate(members):
            if not allow_empty and not _member_has_visual_content(item):
                continue
            path = item.get("preview_path") or (item["path"] if item["media_kind"] == "image" else "")
            if item["media_kind"] == "group":
                # Covers may contain axes markers; reference images must be
                # rebuilt from actual members and exclude pure Empty markers.
                path = (path or (group_preview_path(item["path"]) if item.get("path") else "")) if allow_empty else ""
                if not path:
                    path = str(Path(directory) / f"group-{index}.png")
                    render_group_members(context, item.get("members") or asset_group_members(item["path"]), path, resolution=256, allow_empty=allow_empty)
            if not path and item["media_kind"] == "model":
                path = str(Path(directory) / f"model-{index}.png")
                if item.get("model_structure") == "empty":
                    if not allow_empty:
                        continue
                    empty_object_preview(context, None, path)
                else:
                    from .model_reference_render import render_model_reference

                    render_model_reference(context, path, file_path=item["path"], resolution=256)
            if not path:
                continue
            image = bpy.data.images.load(str(path), check_existing=False)
            try:
                width, height = image.size
                if width < 1 or height < 1:
                    continue
                raw = np.empty(width * height * 4, dtype=np.float32)
                image.pixels.foreach_get(raw)
                raw = raw.reshape(height, width, 4)
                factor = min((cell_w - 8) / width, (cell_h - 8) / height)
                shown_w, shown_h = max(1, int(width * factor)), max(1, int(height * factor))
                resized = raw[np.linspace(0, height - 1, shown_h).astype(int)[:, None], np.linspace(0, width - 1, shown_w).astype(int)]
                x = (index % columns) * cell_w + (cell_w - shown_w) // 2
                y = side - ((index // columns) + 1) * cell_h + (cell_h - shown_h) // 2
                pixels[y:y + shown_h, x:x + shown_w] = resized
                visible += 1
            finally:
                bpy.data.images.remove(image)
    if not visible:
        raise AssetTransferError("Resource group contains no visible content for an image reference")
    _write_pixels(output_path, pixels)


def _member_has_visual_content(item, depth=1):
    if depth > 8:
        raise ValueError("Resource group nesting exceeds the depth limit")
    if item["media_kind"] == "group":
        return any(_member_has_visual_content(child, depth + 1)
                   for child in (item.get("members") or asset_group_members(item["path"])))
    if item["media_kind"] == "model":
        return item.get("model_structure") != "empty"
    return item["media_kind"] in {"image", "video"}


def render_group_members(context, members, output_path, *, resolution=1024, allow_empty=False):
    from .asset_transfer import AssetDataTransaction, AssetTransferError
    from ..ops.asset_drop import import_group_members

    if not any(item.get("matrix") is not None for item in members):
        return _compose_contact_sheet(context, members, output_path, resolution, allow_empty=allow_empty)
    transaction = AssetDataTransaction(context)
    try:
        root = import_group_members(context, members, preview=True)
        context.view_layer.update()
        geometry = tuple(obj for obj in root.children_recursive if obj.type in {"MESH", "CURVE", "SURFACE", "FONT", "META"})
        if not geometry:
            if allow_empty:
                return empty_object_preview(context, root, output_path, resolution=resolution)
            raise AssetTransferError("Resource group contains no visible content for an image reference")
        from .model_reference_render import render_model_reference

        render_model_reference(context, output_path, objects=geometry, resolution=resolution)
    finally:
        transaction.cleanup(rollback=True)


def materialize_group_payload(context, payload):
    from .asset_transfer import _existing_file, _snapshot_path, discard_materialized_payload

    if not payload.group_items:
        inspect_asset_group(_existing_file(payload.path))
        return replace(payload, path=_existing_file(payload.path))
    members, owned = _prepared_members(context, payload)
    try:
        with tempfile.TemporaryDirectory(prefix="bas_group_cover_") as directory:
            preview = str(Path(directory) / "preview.png")
            try:
                render_group_members(context, members, preview, resolution=256, allow_empty=True)
            except Exception:
                from ..logger import logger

                logger.debug("Resource group cover is unavailable", exc_info=True)
                preview = ""
            with _snapshot_path(".basgroup") as path:
                write_asset_group(path, members, label=payload.label, preview_path=preview)
        return replace(payload, path=path)
    finally:
        for original, resolved in reversed(owned):
            discard_materialized_payload(original, resolved)


def render_group_payload_preview(context, payload, output_path):
    """Render live groups without copying original videos into an archive."""
    from .asset_transfer import discard_materialized_payload

    members, owned = _prepared_members(context, payload, preview_only=True)
    try:
        render_group_members(context, members, output_path, resolution=256, allow_empty=True)
    finally:
        for original, resolved in reversed(owned):
            discard_materialized_payload(original, resolved)


def materialize_group_reference(context, payload):
    from .asset_transfer import _snapshot_path, discard_materialized_payload

    owned = []
    if payload.group_items:
        members, owned = _prepared_members(context, payload, preview_only=True)
    else:
        members = asset_group_members(payload.path)
    try:
        with _snapshot_path(".png") as path:
            render_group_members(context, members, path)
        return replace(payload, media_kind="image", source="group_snapshot", path=path,
                       scene_object="", scene_objects=(), group_items=(), model_structure="", preview_path="")
    finally:
        for original, resolved in reversed(owned):
            discard_materialized_payload(original, resolved)
