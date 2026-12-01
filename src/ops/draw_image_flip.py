from __future__ import annotations

import bpy
import numpy as np

from ..i18n.translations.zh_HANS import OPS_TCTX
from .canvas_image_tools import _is_draw_image_object
from .copy_material_image_to_clipboard import first_image_from_object_materials
from .object_targets import collect_target_objects
from ..i18n import PROP_TCTX


class BAS_OT_draw_image_flip(bpy.types.Operator):
    """Flip active draw-image layer on local axis."""

    bl_idname = "bas.draw_image_flip"
    bl_label = "Flip Draw Image"
    bl_description = "Flip active draw image pixels horizontally or vertically"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO"}

    direction: bpy.props.EnumProperty(
        name="Direction",
        items=(
            ("HORIZONTAL", "Horizontal Flip", "Flip image horizontally on local X axis"),
            ("VERTICAL", "Vertical Flip", "Flip image vertically on local Z axis"),
        ),
        default="HORIZONTAL",
        translation_context=PROP_TCTX,
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return bool(collect_target_objects(context, _is_draw_image_object))

    def execute(self, context: bpy.types.Context):
        targets = collect_target_objects(context, _is_draw_image_object)
        if not targets:
            return {"CANCELLED"}

        success_count = 0
        error_count = 0

        for obj in targets:
            image = first_image_from_object_materials(obj)
            if not image:
                error_count += 1
                continue

            width, height = int(image.size[0]), int(image.size[1])
            if width <= 0 or height <= 0:
                error_count += 1
                continue

            total_values = len(image.pixels)
            pixel_count = width * height
            if pixel_count <= 0 or total_values % pixel_count != 0:
                error_count += 1
                continue

            channels = total_values // pixel_count
            src = np.empty(total_values, dtype=np.float32)
            image.pixels.foreach_get(src)
            pixels = src.reshape(height, width, channels)

            if self.direction == "HORIZONTAL":
                flipped = np.ascontiguousarray(pixels[:, ::-1, :])
            elif self.direction == "VERTICAL":
                flipped = np.ascontiguousarray(pixels[::-1, :, :])
            else:
                error_count += 1
                continue

            image.pixels.foreach_set(flipped.reshape(-1))
            image.update()
            success_count += 1

        if success_count == 0:
            self.report({"ERROR"}, bpy.app.translations.pgettext("No image texture found in materials"))
            return {"CANCELLED"}
        if error_count:
            self.report({"WARNING"}, bpy.app.translations.pgettext("Flipped %d objects, skipped %d") % (success_count, error_count))

        return {"FINISHED"}
