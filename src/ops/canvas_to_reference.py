from __future__ import annotations

from pathlib import Path

import bpy

from ..i18n.translations.zh_HANS import OPS_TCTX
from .canvas_image_tools import _is_draw_image_object
from .copy_material_image_to_clipboard import first_image_from_object_materials, _resolve_image_path
from .object_targets import collect_target_objects


def _resolve_ai_studio_app():
    from ..studio.panels.app import AIStudio

    app = AIStudio.get_instance()
    if app:
        return app
    apps = AIStudio.list_apps()
    if apps:
        return apps[0]
    return None


class BAS_OT_canvas_to_reference_images(bpy.types.Operator):
    bl_idname = "bas.canvas_to_reference_images"
    bl_label = "Send to Reference"
    bl_description = "Send selected canvas to reference list"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return bool(collect_target_objects(context, _is_draw_image_object))

    def execute(self, context: bpy.types.Context):
        app = _resolve_ai_studio_app()
        if not app:
            self.report({"ERROR"}, bpy.app.translations.pgettext("InfHeartOS is unavailable"))
            return {"CANCELLED"}

        image_list = app.client_wrapper.get_image_list()
        targets = collect_target_objects(context, _is_draw_image_object)
        if not targets:
            self.report({"ERROR"}, bpy.app.translations.pgettext("Select at least one canvas"))
            return {"CANCELLED"}

        try:
            limit = int((app.client.get_meta("reference_images") or {}).get("limit", 10))
        except Exception:
            limit = 10

        added = 0
        skipped = 0
        existing_names: list[str] = []
        for obj in targets:
            image = first_image_from_object_materials(obj)
            if not image:
                skipped += 1
                continue

            image_path = _resolve_image_path(image)
            if not image_path:
                skipped += 1
                continue
            abs_path = bpy.path.abspath(image_path)
            if not abs_path or not Path(abs_path).exists():
                skipped += 1
                continue
            if abs_path in image_list:
                existing_names.append(obj.name)
                continue
            if len(image_list) >= limit:
                break
            image_list.append(abs_path)
            added += 1

        image_list.clamp(limit)
        if added:
            msg = bpy.app.translations.pgettext("Sent %d to references")
            self.report({"INFO"}, msg % added)
        if existing_names:
            existing_msg = bpy.app.translations.pgettext("Already in reference images: %s")
            self.report({"INFO"}, existing_msg % ", ".join(existing_names))
        if skipped:
            skip_msg = bpy.app.translations.pgettext("Skipped: %d")
            self.report({"INFO"}, skip_msg % skipped)
        if added == 0:
            self.report({"WARNING"}, bpy.app.translations.pgettext("Nothing sent to references"))
            return {"CANCELLED"}
        return {"FINISHED"}
