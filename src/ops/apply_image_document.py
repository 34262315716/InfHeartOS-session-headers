"""One-step Blender Undo command for an image document's explicit target."""
from __future__ import annotations

from pathlib import Path

import bpy

from ..studio.image_edit.blender_target import TargetConflict, apply_document_to_target
from ..studio.image_edit.document import ImageDocument
from ..i18n import PROP_TCTX


class BAS_OT_apply_image_document(bpy.types.Operator):
    bl_idname = "bas.apply_image_document"
    bl_label = "Apply Image to Target"
    bl_description = "Apply the current image document to its original object material slot"
    bl_options = {"REGISTER", "UNDO"}

    workspace: bpy.props.StringProperty(name="Document Workspace", subtype="DIR_PATH", translation_context=PROP_TCTX)
    document_id: bpy.props.StringProperty(name="Document ID", translation_context=PROP_TCTX)
    revision: bpy.props.IntProperty(name="Document Revision", default=-1, min=-1, translation_context=PROP_TCTX)
    output_directory: bpy.props.StringProperty(name="Output Directory", subtype="DIR_PATH", translation_context=PROP_TCTX)

    def execute(self, context: bpy.types.Context) -> set[str]:
        try:
            if not self.workspace or not self.document_id or self.revision < 0:
                raise TargetConflict("A document ID and revision are required")
            document = ImageDocument.recover(Path(self.workspace))
            if document.id != self.document_id or document.revision != self.revision:
                raise TargetConflict("The image document changed; review the target again")
            result = apply_document_to_target(
                document, output_directory=self.output_directory or None,
            )
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Applied to {result.object_name}: {result.png_path}")
        return {"FINISHED"}
