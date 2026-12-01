from pathlib import Path

import bpy
from bpy_extras.io_utils import ImportHelper

from ..logger import logger
from ..i18n.translations.zh_HANS import OPS_TCTX
from ..utils import png_name_suffix, refresh_image_preview, get_temp_folder, save_image_to_temp_folder
from ..utils.blender_dialogs import track_dialog
from ..i18n import PROP_TCTX


def add_reference_image(context, image, image_name=False):
    ai = context.scene.blender_ai_studio_property
    if image is None or any(item.image == image for item in ai.reference_images):
        return False
    ri = ai.reference_images.add()
    ri.image = image
    ri.name = png_name_suffix(image.name, "_reference")
    if image_name:
        image.name = ri.name
    refresh_image_preview(image)
    return True


class SelectReferenceImageByFile(bpy.types.Operator, ImportHelper):
    bl_idname = "bas.select_reference_image_by_file"
    bl_label = "Select Reference By File"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER"}

    # File browser properties
    filename_ext = ""
    filter_glob: bpy.props.StringProperty(
        default="*.jpg;*.jpeg;*.png;*.bmp;*.tif;*.tiff;*.tga;*.exr;*.hdr",
        options={"HIDDEN"},
    )

    # 定义一个用于多文件选择的集合属性
    files: bpy.props.CollectionProperty(
        type=bpy.types.OperatorFileListElement,
        options={'HIDDEN', 'SKIP_SAVE'}
    )
    # 用于存放所选文件夹路径的属性
    directory: bpy.props.StringProperty(
        subtype='DIR_PATH',
        options={'HIDDEN', 'SKIP_SAVE'}
    )

    def execute(self, context):
        added = False
        for file in self.files:
            img_path = Path(self.directory).joinpath(file.name).as_posix()
            try:
                image = bpy.data.images.load(img_path, check_existing=True)
                added = add_reference_image(context, image) or added
            except (RuntimeError, OSError) as exc:
                logger.warning("Unable to import reference image %s: %s", img_path, exc)
                self.report({"WARNING"}, str(exc))
        return {"FINISHED"} if added else {"CANCELLED"}


class SelectReferenceImageByImage(bpy.types.Operator):
    bl_idname = "bas.select_reference_image_by_image"
    bl_label = "Select Reference By Bl Image"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER"}

    icon_scale: bpy.props.FloatProperty(default=4, min=0.2, max=10, name="Icon Scale", translation_context=PROP_TCTX)

    def invoke(self, context, event):
        for i in bpy.data.images:
            if not i.preview:
                i.preview_ensure()
        wm = context.window_manager
        return track_dialog(self, wm.invoke_props_dialog(**{"operator": self, "width": 300}))

    def execute(self, context):
        image = getattr(context, "image", None)
        if image:
            print(self.bl_idname)
            add_reference_image(context, image)
            return {"FINISHED"}
        return {"CANCELLED"}

    def draw(self, context):
        ai = context.scene.blender_ai_studio_property
        layout = self.layout
        layout.prop(self, "icon_scale")
        count = 0
        for i in bpy.data.images:
            if i not in ai.all_references_images and not i.blender_ai_studio_property.is_mask_image:
                if i.preview:
                    box = layout.box()
                    row = box.row()
                    row.operator_context = "EXEC_DEFAULT"
                    row.context_pointer_set("image", i)
                    row.template_icon(i.preview.icon_id, scale=self.icon_scale)
                    col = row.column()
                    col.operator(self.bl_idname, text=i.name, translate=False, emboss=False, icon="RESTRICT_SELECT_OFF")
                    count += 1
                else:
                    i.preview_ensure()
        if count == 0:
            layout.label(text="No images")


class ReplaceReferenceImage(bpy.types.Operator):
    bl_idname = "bas.replace_reference_image"
    bl_label = "Replace Reference Image"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER"}

    icon_scale: bpy.props.FloatProperty(default=4, min=0.2, max=10, name="Icon Scale", translation_context=PROP_TCTX)
    index: bpy.props.IntProperty()

    def invoke(self, context, event):
        for i in bpy.data.images:
            if not i.preview:
                i.preview_ensure()
        wm = context.window_manager
        return track_dialog(self, wm.invoke_props_dialog(**{"operator": self, "width": 300}))

    def execute(self, context):
        image = getattr(context, "image", None)
        if image:
            oii = context.scene.blender_ai_studio_property
            if not 0 <= self.index < len(oii.reference_images):
                return {"CANCELLED"}
            oii.reference_images[self.index].image = image
            refresh_image_preview(image)
            print(self.bl_idname, image, self.index)
            return {"FINISHED"}
        return {"CANCELLED"}

    def draw(self, context):
        ai = context.scene.blender_ai_studio_property
        layout = self.layout
        layout.prop(self, "icon_scale")
        for i in bpy.data.images:
            if i not in ai.all_references_images and not i.blender_ai_studio_property.is_mask_image:
                if i.preview:
                    box = layout.box()
                    row = box.row()
                    row.operator_context = "EXEC_DEFAULT"
                    row.context_pointer_set("image", i)
                    row.template_icon(i.preview.icon_id, scale=self.icon_scale)
                    col = row.column()
                    col.operator(self.bl_idname, text=i.name, translate=False, emboss=False).index = self.index
                    col.operator(
                        self.bl_idname,
                        icon="RESTRICT_SELECT_OFF",
                    ).index = self.index
                else:
                    i.preview_ensure()


class RemoveReferenceImage(bpy.types.Operator):
    bl_idname = "bas.remove_reference_image"
    bl_label = "Remove Reference Image"
    bl_options = {"REGISTER"}

    index: bpy.props.IntProperty()

    def execute(self, context):
        ai = context.scene.blender_ai_studio_property
        if not 0 <= self.index < len(ai.reference_images):
            return {"CANCELLED"}
        ai.reference_images.remove(self.index)
        return {"FINISHED"}


class ClipboardPasteReferenceImage(bpy.types.Operator):
    bl_idname = "bas.clipboard_paste_reference_image"
    bl_label = "Paste Reference Image"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        is_image_editor = context.area and context.area.type == "IMAGE_EDITOR"
        # try:
        #     return bpy.ops.image.clipboard_paste.poll() and is_image_editor
        # except Exception:
        return is_image_editor

    def execute(self, context):
        if not getattr(context.space_data, "type", None) == "IMAGE_EDITOR":
            return {"CANCELLED"}

        old_image = context.space_data.image
        try:
            result = bpy.ops.image.clipboard_paste()
            if result != {"FINISHED"}:
                logger.warning("Paste image failed: %s", result)
                return {"CANCELLED"}
            new_image = context.space_data.image
            if new_image is None or new_image == old_image:
                return {"CANCELLED"}
            image_save_path = get_temp_folder(prefix="paste_image")
            if not save_image_to_temp_folder(new_image, image_save_path):
                self.report({"ERROR"}, bpy.app.translations.pgettext("Could not save the reference image"))
                return {"CANCELLED"}
            add_reference_image(context, new_image)
        except Exception as e:
            logger.exception("Paste reference image failed")
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        finally:
            # Pasting must never silently replace the image being edited,
            # including when saving the temporary reference fails.
            context.space_data.image = old_image
        return {"FINISHED"}
