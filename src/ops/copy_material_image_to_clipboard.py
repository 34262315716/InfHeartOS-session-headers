from __future__ import annotations

from pathlib import Path

import bpy

from ..i18n.translations.zh_HANS import OPS_TCTX
from ..utils import get_temp_folder, save_image_to_temp_folder
from ..utils.canvas_type import is_video_canvas_object


def first_image_from_object_materials(obj: bpy.types.Object) -> bpy.types.Image | None:
    seen: set[int] = set()
    for slot in obj.material_slots:
        mat = slot.material
        if not mat or not getattr(mat, "use_nodes", False) or not mat.node_tree:
            continue
        for node in mat.node_tree.nodes:
            if getattr(node, "type", None) != "TEX_IMAGE":
                continue
            img = getattr(node, "image", None)
            if not img:
                continue
            key = img.as_pointer()
            if key in seen:
                continue
            seen.add(key)
            return img
    return None


# Image sources whose pixels are not one still picture the material tools can edit.
_NON_STILL_IMAGE_SOURCES = frozenset({"MOVIE", "SEQUENCE", "VIEWER"})


def has_still_material_image(obj: bpy.types.Object | None) -> bool:
    """Whether ``obj`` carries a still material image the image tools act on (never a video canvas)."""
    if obj is None or is_video_canvas_object(obj):
        return False
    image = first_image_from_object_materials(obj)
    return image is not None and image.source not in _NON_STILL_IMAGE_SOURCES


def _resolve_image_path(image: bpy.types.Image) -> str | None:
    """A file showing the image's current pixels.

    Unsaved paint (Blender's own brush on a board) exists only in memory, so a
    dirty image is exported to a temporary copy instead of using its source file.
    """
    filepath_raw = getattr(image, "filepath_raw", "") or ""
    if image.packed_file or not filepath_raw or image.is_dirty:
        temp_dir = get_temp_folder(prefix="bas_mat_clip", suffix="_img")
        saved = save_image_to_temp_folder(image, temp_dir)
        if saved and Path(saved).exists():
            return saved
        return None

    abs_path = bpy.path.abspath(filepath_raw)
    if abs_path and Path(abs_path).exists():
        return abs_path

    return filepath_raw or None


class CopyMaterialImageToClipboard(bpy.types.Operator):
    """Copy material image to clipboard"""

    bl_idname = "bas.copy_material_image_to_clipboard"
    bl_label = "Material -> Clipboard"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        obj = context.active_object
        return obj is not None and len(getattr(obj, "material_slots", [])) > 0

    def execute(self, context: bpy.types.Context):
        obj = context.active_object
        if not obj:
            self.report({"ERROR"}, bpy.app.translations.pgettext("No active object"))
            return {"CANCELLED"}

        image = first_image_from_object_materials(obj)
        if not image:
            self.report(
                {"ERROR"},
                bpy.app.translations.pgettext("No image texture found in materials"),
            )
            return {"CANCELLED"}

        path = _resolve_image_path(image)
        if not path:
            self.report(
                {"ERROR"},
                bpy.app.translations.pgettext("Could not resolve image file path"),
            )
            return {"CANCELLED"}

        result = bpy.ops.bas.copy_image_to_clipboard_by_path(image_path=path)
        if result == {"FINISHED"}:
            self.report(
                {"INFO"},
                bpy.app.translations.pgettext('Copied "%s" to clipboard') % image.name,
            )
        return result
