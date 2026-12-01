"""Render a history-card cover image from a generated glTF model."""

from __future__ import annotations

from pathlib import Path

import bpy

from .model_import import ModelImportError, _import_model_objects
from ...logger import logger
from ...utils.render import (
    BlenderRenderHelper,
    capture_render_context,
    render_object_preview,
)


_DATA_COLLECTIONS = (
    "objects",
    "meshes",
    "armatures",
    "cameras",
    "lights",
    "materials",
    "collections",
)


def _snapshot_scene_data() -> dict[str, set]:
    return {
        name: set(getattr(bpy.data, name))
        for name in _DATA_COLLECTIONS
    }


def _remove_created_data(before: dict[str, set]) -> None:
    for obj in tuple(set(bpy.data.objects) - before["objects"]):
        try:
            bpy.data.objects.remove(obj, do_unlink=True)
        except Exception:
            logger.exception("Unable to remove imported thumbnail object")
    for collection in tuple(set(bpy.data.collections) - before["collections"]):
        try:
            bpy.data.collections.remove(collection)
        except Exception:
            logger.exception("Unable to remove imported thumbnail collection")
    for name in ("meshes", "armatures", "cameras", "lights", "materials"):
        datablocks = getattr(bpy.data, name)
        for data in tuple(set(datablocks) - before[name]):
            try:
                datablocks.remove(data)
            except Exception:
                logger.exception("Unable to remove imported thumbnail %s", name)


def _isolate_objects(keep: list[bpy.types.Object]) -> list[bpy.types.Object]:
    keep_set = set(keep)
    hidden: list[bpy.types.Object] = []
    scene = bpy.context.scene
    for obj in scene.objects:
        if obj in keep_set or obj.hide_render:
            continue
        obj.hide_render = True
        hidden.append(obj)
    return hidden


def _restore_isolated(hidden: list[bpy.types.Object]) -> None:
    for obj in hidden:
        try:
            obj.hide_render = False
        except ReferenceError:
            continue


def render_model_file_thumbnail(
    file_path: str,
    output_path: str,
    context: dict[str, object] | None = None,
) -> str:
    """Import a glTF model, render a 3/4 preview, then restore the scene."""
    if context is None:
        context = capture_render_context()

    blender_busy = bool(bpy.app.is_job_running("RENDER"))
    owner = object()
    if blender_busy or not BlenderRenderHelper.try_begin_rendering(
        blender_busy,
        owner,
    ):
        raise RuntimeError("Another render is in progress")

    before = _snapshot_scene_data()
    hidden: list[bpy.types.Object] = []
    edit = bpy.context.preferences.edit
    old_undo = bool(edit.use_global_undo)
    edit.use_global_undo = False
    try:
        imported = _import_model_objects(file_path)
        mesh_names = [obj.name for obj in imported if obj.type == "MESH"]
        if not mesh_names:
            raise ModelImportError(
                "No mesh objects imported from model: {path}",
                path=file_path,
            )
        hidden = _isolate_objects(imported)
        return render_object_preview(context, mesh_names, output_path)
    finally:
        _remove_created_data(before)
        _restore_isolated(hidden)
        edit.use_global_undo = old_undo
        BlenderRenderHelper.end_rendering(owner)


def render_scene_object_thumbnail(obj: bpy.types.Object, output_path: str, resolution: int = 384) -> str:
    """Render one scene mesh as it looks now in an isolated 3/4 preview, then restore the scene."""
    context = capture_render_context()
    blender_busy = bool(bpy.app.is_job_running("RENDER"))
    owner = object()
    if blender_busy or not BlenderRenderHelper.try_begin_rendering(blender_busy, owner):
        raise RuntimeError("Another render is in progress")
    hidden: list[bpy.types.Object] = []
    edit = bpy.context.preferences.edit
    old_undo = bool(edit.use_global_undo)
    edit.use_global_undo = False
    try:
        hidden = _isolate_objects([obj])
        return render_object_preview(context, [obj.name], output_path, resolution)
    finally:
        _restore_isolated(hidden)
        edit.use_global_undo = old_undo
        BlenderRenderHelper.end_rendering(owner)


def thumbnail_output_path(model_path: str) -> Path:
    """Prefer a PNG beside the model; fall back to a writable temp file."""
    source = Path(model_path)
    candidate = source.with_name(f"{source.stem}_thumb.png")
    probe = candidate.parent / f".bas_thumb_write_{id(candidate)}"
    try:
        if candidate.parent.is_dir():
            probe.write_bytes(b"")
            return candidate
    except OSError:
        pass
    finally:
        probe.unlink(missing_ok=True)
    from ...utils import get_temp_folder

    return Path(get_temp_folder(prefix="thumb")) / candidate.name
