from pathlib import Path

import bpy

from ..i18n import OPS_TCTX, PROP_TCTX
from ..utils.world import apply_image_as_world_hdri


class ApplyImageToWorldEnvironment(bpy.types.Operator):
    """Apply an image as HDRI to the scene world environment."""

    bl_idname = "bas.apply_image_to_world_environment"
    bl_label = "Apply to World"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO"}

    image_path: bpy.props.StringProperty(name="Image Path", subtype="FILE_PATH", translation_context=PROP_TCTX)

    def execute(self, context):
        path = Path(self.image_path)
        if not path.exists() or not path.is_file():
            self.report({"ERROR"}, bpy.app.translations.pgettext("Image not found"))
            return {"CANCELLED"}

        try:
            apply_image_as_world_hdri(str(path))
        except Exception:
            self.report({"ERROR"}, bpy.app.translations.pgettext("Failed to apply image to world environment"))
            return {"CANCELLED"}

        self.report({"INFO"}, bpy.app.translations.pgettext("Applied to world environment"))
        return {"FINISHED"}
