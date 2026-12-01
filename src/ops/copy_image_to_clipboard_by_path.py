import bpy

from ..i18n import OPS_TCTX
from ..logger import logger


class CopyImageToClipboardByPath(bpy.types.Operator):
    """将指定路径的图片复制到系统剪贴板。"""
    bl_idname = "bas.copy_image_to_clipboard_by_path"
    bl_label = "Copy Image To Clipboard By Path"
    bl_translation_context = OPS_TCTX
    bl_options = {'REGISTER'}
    image_path: bpy.props.StringProperty(subtype="FILE_PATH")

    def execute(self, context: bpy.types.Context) -> set[str]:
        image = None
        try:
            try:
                path = bpy.path.abspath(self.image_path)
                # This operator owns only its new datablock, even if the same
                # source is already open or has unsaved edits in Blender.
                image = bpy.data.images.load(path, check_existing=False)
            except Exception:
                logger.exception("Failed to load clipboard image: %s", self.image_path)
                self.report({"ERROR"}, bpy.app.translations.pgettext("Failed to load image"))
                return {"CANCELLED"}

            # clipboard_copy consumes edit_image directly. Creating and closing
            # a window here invalidates the live Studio modal's context while
            # its scheduled-action queue is still draining.
            with bpy.context.temp_override(edit_image=image):
                result = bpy.ops.image.clipboard_copy()
            if result != {"FINISHED"}:
                self.report({"ERROR"}, bpy.app.translations.pgettext("Copy to clipboard failed"))
                return {"CANCELLED"}
            return {"FINISHED"}
        except Exception:
            logger.exception("Failed to copy image to the system clipboard: %s", self.image_path)
            self.report({"ERROR"}, bpy.app.translations.pgettext("Copy to clipboard failed"))
            return {"CANCELLED"}
        finally:
            if image is not None:
                bpy.data.images.remove(image)
