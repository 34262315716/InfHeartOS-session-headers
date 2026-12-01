from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import bpy

from ..i18n.translations.zh_HANS import OPS_TCTX
from ..studio.inbox.milestones import capture_owner, record_milestone
from .copy_material_image_to_clipboard import first_image_from_object_materials
from .object_targets import collect_targets_with_material_slots


class ExportMaterialImage(bpy.types.Operator):
    """Export the first image texture from the active object's materials."""

    bl_idname = "bas.export_material_image"
    bl_label = "Export Image"
    bl_description = "Export first image texture from active object materials"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER"}

    filepath: bpy.props.StringProperty(subtype="FILE_PATH")
    inbox_owner_key: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    inbox_event_id: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})
    filter_glob: bpy.props.StringProperty(
        default="*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff;*.tga;*.exr;*.hdr;*.webp",
        options={"HIDDEN"},
    )

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return bool(collect_targets_with_material_slots(context))

    def invoke(self, context: bpy.types.Context, event: bpy.types.Event):
        targets = collect_targets_with_material_slots(context)
        if not targets:
            self.report({"ERROR"}, bpy.app.translations.pgettext("No active object"))
            return {"CANCELLED"}

        obj = targets[0]
        image = first_image_from_object_materials(obj)
        if not image:
            self.report({"ERROR"}, bpy.app.translations.pgettext("No image texture found in materials"))
            return {"CANCELLED"}

        default_dir = bpy.path.abspath("//")
        safe_name = image.name.replace("/", "_").replace("\\", "_")
        self.filepath = str(Path(default_dir) / f"{safe_name}.png")
        self._capture_inbox_action()
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def _capture_inbox_action(self) -> None:
        if not self.inbox_event_id:
            self.inbox_event_id = uuid4().hex
            self.inbox_owner_key = capture_owner()

    def execute(self, context: bpy.types.Context):
        self._capture_inbox_action()
        targets = collect_targets_with_material_slots(context)
        if not targets:
            self.report({"ERROR"}, bpy.app.translations.pgettext("No active object"))
            return {"CANCELLED"}

        if not self.filepath:
            self.report({"ERROR"}, bpy.app.translations.pgettext("Please select an export path"))
            return {"CANCELLED"}
        output_path = Path(self.filepath)
        if not output_path.suffix:
            output_path = output_path.with_suffix(".png")

        output_path.parent.mkdir(parents=True, exist_ok=True)

        exported = 0
        skipped = 0
        for obj in targets:
            image = first_image_from_object_materials(obj)
            if not image:
                skipped += 1
                continue

            if len(targets) == 1:
                current_path = output_path
            else:
                safe_obj_name = obj.name.replace("/", "_").replace("\\", "_")
                current_path = output_path.with_name(f"{output_path.stem}_{safe_obj_name}{output_path.suffix}")
            image.save_render(filepath=str(current_path), scene=context.scene)
            if not current_path.is_file() or current_path.stat().st_size <= 0:
                self.report({"ERROR"}, bpy.app.translations.pgettext("Image export failed"))
                return {"CANCELLED"}
            exported += 1

        if exported == 0:
            self.report({"ERROR"}, bpy.app.translations.pgettext("No image texture found in materials"))
            return {"CANCELLED"}
        record_milestone(self.inbox_owner_key, "work_exported", self.inbox_event_id)
        self.report({"INFO"}, bpy.app.translations.pgettext('Exported %d images to "%s"') % (exported, str(output_path.parent)))
        if skipped:
            self.report({"WARNING"}, bpy.app.translations.pgettext("Skipped %d objects") % skipped)
        return {"FINISHED"}

