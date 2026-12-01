from array import array
from pathlib import Path

import bpy

from ..i18n.translations.zh_HANS import OPS_TCTX
from ..logger import logger
from ..utils import png_name_suffix, refresh_image_preview, get_edit_main_image, get_temp_folder
from ..utils.blender_dialogs import track_dialog


_MASK_COLOR = (0.938686, 0.584079, 0.011612)


def _mask_origin(image):
    if image and image.blender_ai_studio_property.is_mask_image:
        return image.blender_ai_studio_property.origin_image
    return None


def get_active_mask(context, origin_image=None):
    """Return only a mask owned by the image currently being edited."""
    displayed = getattr(context.space_data, "image", None)
    if origin_image is None:
        origin_image = _mask_origin(displayed) or displayed
    if origin_image is None:
        return None

    if _mask_origin(displayed) == origin_image:
        return displayed

    active = context.scene.blender_ai_studio_property.active_mask
    if _mask_origin(active) == origin_image:
        return active
    return None


def _set_paint_value(settings, name, value):
    if settings is not None and hasattr(settings, name):
        setattr(settings, name, value)


def _snapshot_image(image, name):
    width, height = map(int, image.size[:2])
    if width <= 0 or height <= 0:
        raise RuntimeError("Source image has no pixel data")

    mask = bpy.data.images.new(
        name,
        width=width,
        height=height,
        alpha=getattr(image, "channels", 4) == 4,
        float_buffer=bool(getattr(image, "is_float", False)),
    )
    try:
        for attribute in ("alpha_mode",):
            if hasattr(image, attribute) and hasattr(mask, attribute):
                setattr(mask, attribute, getattr(image, attribute))
        source_colorspace = getattr(image, "colorspace_settings", None)
        mask_colorspace = getattr(mask, "colorspace_settings", None)
        if source_colorspace is not None and mask_colorspace is not None:
            mask_colorspace.name = source_colorspace.name
            if hasattr(source_colorspace, "is_data") and hasattr(mask_colorspace, "is_data"):
                mask_colorspace.is_data = source_colorspace.is_data
        # Color-space changes invalidate Blender's generated image buffer.
        # Set metadata before writing the source pixels, otherwise they reset.
        pixels = array("f", [0.0]) * (width * height * 4)
        image.pixels.foreach_get(pixels)
        mask.pixels.foreach_set(pixels)
        mask.update()
        return mask
    except Exception:
        bpy.data.images.remove(mask)
        raise


def _persist_mask_image(image):
    # Keep a backing file in the add-on cache, like generation results. Blender
    # may repack from that path on .blend save; an already deleted source emits
    # errors even when the packed pixels themselves are valid.
    path = Path(get_temp_folder(prefix="mask")) / png_name_suffix(image.name)
    image.file_format = "PNG"
    image.save(filepath=path.as_posix(), save_copy=False)
    packed_bytes = path.read_bytes()
    image.source = "FILE"
    image.filepath = path.as_posix()
    image.pack(data=packed_bytes, data_len=len(packed_bytes))
    if image.packed_file is None:
        raise RuntimeError("Image data was not packed")


class PublicPoll:
    bl_options = {"REGISTER"}
    bl_translation_context = OPS_TCTX

    @classmethod
    def poll(cls, context):
        space = context.space_data
        image = getattr(space, "image", None)
        return image


class SwitchPaint:
    def start_switch(self, context):
        space = context.space_data
        self.run_count = 0
        self._brush_activation_attempted = False
        space.ui_mode = "PAINT"
        context.window_manager.modal_handler_add(self)  # 进入modal为了切换笔刷及画笔颜色
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        from bl_ui.properties_paint_common import UnifiedPaintPanel

        space = context.space_data
        if space.ui_mode == "PAINT":
            space.uv_editor.show_uv = False
        paint_settings = UnifiedPaintPanel.paint_settings(context)
        if paint_settings:
            if not self._brush_activation_attempted:
                self._brush_activation_attempted = True
                try:
                    bpy.ops.brush.asset_activate(
                        "EXEC_DEFAULT",
                        False,
                        asset_library_type="ESSENTIALS",
                        asset_library_identifier="",
                        relative_asset_identifier=(
                            r"brushes\essentials_brushes-mesh_texture.blend"
                            r"\Brush\Paint Hard Pressure"
                        ),
                    )
                except (AttributeError, RuntimeError, TypeError) as exc:
                    # The essentials asset may be unavailable in custom installs.
                    # The currently selected image-paint brush remains usable.
                    logger.warning("Unable to activate the mask paint brush: %s", exc)

            paint_settings = UnifiedPaintPanel.paint_settings(context)
            brush = getattr(paint_settings, "brush", None)
            unified = getattr(paint_settings, "unified_paint_settings", None)
            if unified is None:
                unified = getattr(
                    getattr(context, "tool_settings", None), "unified_paint_settings", None
                )
            _set_paint_value(brush, "size", 25)
            _set_paint_value(brush, "color", _MASK_COLOR)
            _set_paint_value(unified, "size", 25)
            _set_paint_value(unified, "color", _MASK_COLOR)
            bpy.ops.ed.undo_push(message="Push Undo")
            return {"FINISHED"}

        if self.run_count > 20:  # 最多等待20次
            return {"CANCELLED"}
        self.run_count += 1
        return {"RUNNING_MODAL"}


class DrawImageMask(bpy.types.Operator, PublicPoll, SwitchPaint):
    bl_idname = "bas.draw_mask"
    bl_label = "Draw Mask"

    def invoke(self, context, event):
        bpy.ops.ed.undo_push(message="Push Undo")
        space = context.space_data

        image = get_edit_main_image(context)

        if image is None or min(image.size[:]) <= 0:
            self.report({"ERROR"}, bpy.app.translations.pgettext("Could not create the mask image"))
            return {"CANCELLED"}
        logger.info("Drawing mask for image %s", image.name)
        image.use_fake_user = True
        scene_prop = context.scene.blender_ai_studio_property

        new_name = png_name_suffix(image.name, "_mask")

        try:
            mask_image = _snapshot_image(image, new_name)
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            logger.error("Unable to snapshot image %s for mask: %s", image.name, exc)
            self.report({"ERROR"}, bpy.app.translations.pgettext("Could not create the mask image"))
            return {"CANCELLED"}
        if mask_image is None:
            self.report({"ERROR"}, bpy.app.translations.pgettext("Could not create the mask image"))
            return {"CANCELLED"}
        mask_image.use_fake_user = True

        mi = scene_prop.mask_images.add()  # 新创建一个mask图
        mi.name = new_name
        mi.image = mask_image
        scene_prop.mask_index = len(scene_prop.mask_images) - 1

        aip = mask_image.blender_ai_studio_property
        aip.is_mask_image = True
        aip.origin_image = image
        aip.is_edit_mask_image = True
        space.image = mask_image

        return self.start_switch(context)


class EditImageMask(bpy.types.Operator, PublicPoll, SwitchPaint):
    bl_idname = "bas.edit_mask"
    bl_label = "Edit Mask"

    def invoke(self, context, event):
        mask_image = getattr(context, "image", None)
        if not mask_image or not mask_image.blender_ai_studio_property.is_mask_image:
            self.report({"ERROR"}, bpy.app.translations.pgettext("Mask image not found"))
            return {"CANCELLED"}
        aip = mask_image.blender_ai_studio_property
        if aip.origin_image is None:
            self.report({"ERROR"}, bpy.app.translations.pgettext("Image not found"))
            return {"CANCELLED"}
        aip.is_edit_mask_image = True
        context.space_data.image = mask_image
        return self.start_switch(context)


class ApplyImageMask(bpy.types.Operator, PublicPoll):
    bl_idname = "bas.apply_image_mask"
    bl_translation_context = OPS_TCTX
    bl_label = "Apply Image Mask"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        space = context.space_data
        image = getattr(space, "image", None)
        return image and image.blender_ai_studio_property.is_mask_image

    def execute(self, context):
        space = context.space_data
        image = getattr(space, "image")
        logger.info("Applying mask image %s", image.name)
        try:
            image.update()
            _persist_mask_image(image)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.error("Unable to persist edited mask image: %s", exc)
            self.report({"ERROR"}, bpy.app.translations.pgettext("Could not save the mask image"))
            return {"CANCELLED"}
        refresh_image_preview(image)
        image.use_fake_user = True
        if image.preview:
            image.preview.reload()

        aip = image.blender_ai_studio_property
        oii = context.scene.blender_ai_studio_property

        aip.is_edit_mask_image = False
        space.image = aip.origin_image or image
        space.ui_mode = "VIEW"
        for index, m in enumerate(oii.mask_images):
            if m.image == image:
                oii.mask_index = index
                continue
        return {"FINISHED"}


class SelectMask(bpy.types.Operator, PublicPoll):
    bl_idname = "bas.select_mask"
    bl_translation_context = OPS_TCTX
    bl_label = "Select Mask"
    bl_options = {"REGISTER"}

    index: bpy.props.IntProperty()

    @classmethod
    def description(cls, context, properties):
        if properties.index == -1:
            return "Not using mask"
        return cls.bl_label

    @classmethod
    def poll(cls, context):
        space = context.space_data
        image = getattr(space, "image", None)
        return image

    def invoke(self, context, event):
        context.scene.blender_ai_studio_property.clear_invalid_data()
        return track_dialog(self, context.window_manager.invoke_popup(self))

    def execute(self, context):
        space = context.space_data
        oii = context.scene.blender_ai_studio_property
        if self.index == -1:
            origin = get_edit_main_image(context)
            oii.mask_index = -1
            if origin:
                space.image = origin
            return {"FINISHED"}
        if not 0 <= self.index < len(oii.mask_images):
            return {"CANCELLED"}
        mask = oii.mask_images[self.index].image
        origin = get_edit_main_image(context)
        if mask is None or _mask_origin(mask) != origin:
            self.report({"ERROR"}, bpy.app.translations.pgettext("Mask image not found"))
            return {"CANCELLED"}
        oii.mask_index = self.index
        space.image = mask
        return {"FINISHED"}

    def draw(self, context):
        layout = self.layout
        self.draw_select_mask(context, layout)

    @staticmethod
    def draw_select_mask(context, layout, use_box=False):
        column = layout.column(align=True)
        column.label(text="Mask History")
        column.operator_context = "EXEC_DEFAULT"
        oii = context.scene.blender_ai_studio_property
        origin = get_edit_main_image(context)
        for index, m in enumerate(oii.mask_images):
            if m.image and _mask_origin(m.image) == origin and m.image.preview:
                box = column.box() if use_box else column.column(align=True)
                box.template_icon(m.image.preview.icon_id, scale=6)
                row = box.row(align=True)
                ops = row.operator("bas.select_mask", text=m.image.name, icon="RESTRICT_SELECT_OFF", translate=False)
                ops.index = index
                ops = row.operator("bas.remove_mask", text="", icon="TRASH")
                ops.index = index
        if len(oii.mask_images) == 0:
            column.label(text="No mask available, please draw")


class RemoveMask(bpy.types.Operator, PublicPoll):
    bl_idname = "bas.remove_mask"
    bl_translation_context = OPS_TCTX
    bl_label = "Remove Mask"
    bl_description = "Remove mask image"
    bl_options = {"REGISTER"}

    index: bpy.props.IntProperty()

    def execute(self, context):
        active_image = context.space_data.image
        oii = context.scene.blender_ai_studio_property
        if self.index == -1:
            origin_image = get_edit_main_image(context)
            oii.mask_index = -1
            if origin_image:
                context.space_data.image = origin_image
            return {"FINISHED"}
        if not 0 <= self.index < len(oii.mask_images):
            return {"CANCELLED"}
        selected_mask = oii.active_mask
        mask_image = oii.mask_images[self.index].image
        origin_image = _mask_origin(mask_image)

        if active_image == mask_image:
            setattr(context.space_data, "image", origin_image)
        oii.mask_images.remove(self.index)
        if len(oii.mask_images) == 0:
            oii.mask_index = -1
        elif selected_mask is not None and selected_mask != mask_image:
            oii.mask_index = next(
                (index for index, item in enumerate(oii.mask_images) if item.image == selected_mask),
                min(self.index, len(oii.mask_images) - 1),
            )
        else:
            oii.mask_index = min(self.index, len(oii.mask_images) - 1)

        return {"FINISHED"}
