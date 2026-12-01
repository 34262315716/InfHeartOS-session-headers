import math
from pathlib import Path

import bpy

from ..i18n import OPS_TCTX
from ..logger import logger
from ..studio.core.exception import TranslatableExceptionMixin
from ..studio.core.asset_origin import decode_asset_origin, write_asset_origin
from ..studio.core.model_import import (
    _run_scene_importer,
    _resolve_model_import, filter_imported_model_objects,
    requires_provider_normalization,
)


def _import_template_objects(filepath: str) -> list[bpy.types.Object]:
    before = set(bpy.data.objects)
    path, kind = _resolve_model_import(filepath)
    _run_scene_importer(path, kind, context=bpy.context)
    imported_objects = filter_imported_model_objects(
        [obj for obj in bpy.data.objects if obj not in before], kind,
    )
    if requires_provider_normalization(kind):
        from ..studio.core.model_import import _set_mesh_origin_to_bottom_and_apply_z_rotation
        for obj in imported_objects:
            _set_mesh_origin_to_bottom_and_apply_z_rotation(obj, z_radians=math.radians(-90.0))
    return imported_objects


class ReplaceModel(bpy.types.Operator):
    bl_idname = "bas.replace_model"
    bl_label = "Replace Model"
    bl_description = "Replace selected objects with imported model"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO"}

    filepath: bpy.props.StringProperty(subtype="FILE_PATH", options={"HIDDEN"})
    origin_json: bpy.props.StringProperty(default="", options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return len(context.selected_objects)

    def execute(self, context: bpy.types.Context) -> set[str]:
        bpy.ops.ed.undo_push(message="Push Undo")
        selected_objects = list(context.selected_objects)
        if not selected_objects:
            return {"CANCELLED"}

        target_matrices = [obj.matrix_world.copy() for obj in selected_objects]
        try:
            template_objects = _import_template_objects(self.filepath)
        except Exception as error:
            logger.exception("Import model failed: %s", self.filepath)
            if isinstance(error, TranslatableExceptionMixin):
                message = error.format_message(bpy.app.translations.pgettext)
            else:
                message = bpy.app.translations.pgettext("Failed to import model")
            self.report({"ERROR"}, message)
            return {"CANCELLED"}
        if not template_objects:
            self.report({"ERROR"}, bpy.app.translations.pgettext("Failed to import model"))
            return {"CANCELLED"}

        anchor_obj = context.view_layer.objects.active or template_objects[0]
        try:
            anchor_inv = anchor_obj.matrix_world.inverted()
            relative_matrices = {obj: anchor_inv @ obj.matrix_world for obj in template_objects}
        except Exception:
            relative_matrices = {obj: obj.matrix_world.copy() for obj in template_objects}

        new_objects = []
        origin = decode_asset_origin(self.origin_json)
        for idx, target_matrix in enumerate(target_matrices):
            if idx == 0:
                group_objects = template_objects
            else:
                group_objects = []
                for template in template_objects:
                    obj = template.copy()
                    if template.data:
                        obj.data = template.data.copy()
                    if template.users_collection:
                        template.users_collection[0].objects.link(obj)
                    else:
                        context.collection.objects.link(obj)
                    group_objects.append(obj)

            for template, obj in zip(template_objects, group_objects):
                obj.matrix_world = target_matrix @ relative_matrices[template]
                write_asset_origin(obj, origin, recursive=False)
                new_objects.append(obj)

        # Use operator delete instead of direct datablock remove for safer undo behavior.
        with context.temp_override(
                selected_objects=selected_objects,
                active_object=selected_objects[0],
                object=selected_objects[0],
        ):
            bpy.ops.object.delete(use_global=False, confirm=False)

        if new_objects:
            bpy.ops.object.select_all(action="DESELECT")
            for obj in new_objects:
                if obj and obj.name in bpy.data.objects:
                    obj.select_set(True)
            if new_objects[0] and new_objects[0].name in bpy.data.objects:
                context.view_layer.objects.active = new_objects[0]

        return {"FINISHED"}
