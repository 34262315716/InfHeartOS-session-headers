import json
from threading import Thread

import bpy

from ..logger import logger
from ..i18n.translations.zh_HANS import OPS_TCTX
from ..utils import load_image
from ..utils.window import foreground_image_edit_window
from ..utils.wm_windows import find_area_window, open_editor_window, resolve_host_window
from ..utils.blender_dialogs import track_dialog


_ASPECT_RATIO_ALIASES = {
    "auto": "auto",
    "Auto": "auto",
    "AUTO": "auto",
}
_RESOLUTION_ALIASES = {
    "05K": "0.5K",
    "512": "0.5K",
}


def _enum_identifiers(owner, prop_name: str) -> tuple[str, ...]:
    try:
        prop = owner.bl_rna.properties[prop_name]
        items = getattr(prop, "enum_items", None) or ()
        return tuple(item.identifier for item in items)
    except (AttributeError, KeyError, ReferenceError, RuntimeError, TypeError):
        return ()


def coerce_enum_identifier(value, identifiers, aliases=None) -> str | None:
    """Map a stored/history value onto a live EnumProperty identifier."""
    if value is None or not identifiers:
        return None
    text = str(value).strip()
    if not text:
        return None
    identifier_set = set(identifiers)
    if text in identifier_set:
        return text
    mapped = (aliases or {}).get(text)
    if mapped in identifier_set:
        return mapped
    lowered = {item.lower(): item for item in identifiers}
    return lowered.get(text.lower())


def _assign_enum(owner, prop_name: str, value, aliases=None) -> None:
    callback_name = "get_models_name_items" if prop_name == "model_name" else f"get_{prop_name}_items"
    callback = getattr(owner, callback_name, None)
    if callback is not None:
        # Blender's RNA enum_items is empty for a dynamic items callback.
        identifiers = tuple(item[0] for item in callback(bpy.context))
    else:
        identifiers = _enum_identifiers(owner, prop_name)
    coerced = coerce_enum_identifier(value, identifiers, aliases)
    if coerced is None:
        logger.info("Skip %s=%r; not in %s", prop_name, value, identifiers)
        return
    setattr(owner, prop_name, coerced)


class ViewImage(bpy.types.Operator):
    bl_idname = "bas.view_image"
    bl_label = "View Image"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER"}
    bl_description = "View image"

    @classmethod
    def poll(cls, context):
        return hasattr(context.space_data, "image")

    def execute(self, context):
        image = getattr(context, "image", None)
        if not image:
            self.report({"ERROR"}, bpy.app.translations.pgettext("No image"))
            return {"CANCELLED"}
        if image.preview:
            image.preview.reload()
        else:
            image.preview_ensure()
        setattr(context.space_data, "image", image)
        return {"FINISHED"}


class RestoreHistory(bpy.types.Operator):
    bl_idname = "bas.restore_history"
    bl_label = "Restore History"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER"}
    bl_description = "Restore AI Edit History"

    @classmethod
    def poll(cls, context):
        return hasattr(context, "history")

    @classmethod
    def description(cls, context, properties):
        history = getattr(context, "history")
        if history:
            text = bpy.app.translations.pgettext("Restore AI Edit History")
            return f"{text}\n%s" % history.more_history_information
        return "Restore AI Edit History"

    def execute(self, context):
        history = getattr(context, "history")
        print(self.bl_idname, history)
        history.restore_history(context)
        return {"FINISHED"}


class OpenImageInNewWindow(bpy.types.Operator):
    bl_idname = "bas.open_image_in_new_window"
    bl_label = "Open Image In New Window"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER"}
    bl_description = "Open image in new window"

    image_path: bpy.props.StringProperty()
    data: bpy.props.StringProperty()

    run_count: bpy.props.IntProperty(default=0)

    @staticmethod
    def get_image_window(context):
        window, _area = find_area_window("IMAGE_EDITOR", dedicated=True)
        return window

    def invoke(self, context, event):
        self._timer = None
        self.run_count = 0
        self.load_data(context)
        image_window = self.get_image_window(context)
        if image_window:
            Thread(target=foreground_image_edit_window, daemon=True).start()
            return self.execute(context)

        if not open_editor_window("IMAGE_EDITOR", dedicated=True):
            logger.error("Unable to open IMAGE_EDITOR window")
            self.report({"ERROR"}, bpy.app.translations.pgettext("No image window"))
            return {"CANCELLED"}

        host = resolve_host_window()
        context.window_manager.modal_handler_add(self)
        try:
            self._timer = context.window_manager.event_timer_add(1 / 60, window=host)
        except TypeError:
            self._timer = context.window_manager.event_timer_add(1 / 60)
        return {"RUNNING_MODAL", "PASS_THROUGH"}

    def load_data(self, context):
        raw_data = (self.data or "").strip()
        if not raw_data:
            # Older/local history entries may not contain restore metadata.
            # Treat that as a valid no-op instead of feeding an empty string to
            # json.loads and emitting a traceback for every image opened.
            return
        try:
            data = json.loads(raw_data)
        except json.JSONDecodeError:
            logger.warning("Ignoring invalid image-edit history data")
            return

        if not isinstance(data, dict):
            logger.warning("Ignoring image-edit history with an unexpected JSON root")
            return

        try:
            spec = data.get("spec") or {}
            if not isinstance(spec, dict):
                logger.warning("Ignoring image-edit history with an invalid spec")
                return
            params = spec.get("params") or {}
            if not isinstance(params, dict):
                logger.warning("Ignoring image-edit history with invalid params")
                return
            oii = context.scene.blender_ai_studio_property
            model_name = spec.get("model_name") or data.get("model_name")
            if model_name:
                _assign_enum(oii, "model_name", model_name)
            oii.prompt = params.get("prompt") or ""
            if "aspect_ratio" in params:
                _assign_enum(
                    oii,
                    "aspect_ratio",
                    params.get("aspect_ratio"),
                    _ASPECT_RATIO_ALIASES,
                )
            if "resolution" in params:
                _assign_enum(
                    oii,
                    "resolution",
                    params.get("resolution"),
                    _RESOLUTION_ALIASES,
                )
        except Exception:
            logger.exception("Failed to restore image-edit params from history")

    def modal(self, context, event):
        result = self.execute(context)
        if "FINISHED" in result or "CANCELLED" in result:
            self._remove_timer(context)
        return result

    def _remove_timer(self, context):
        timer = getattr(self, "_timer", None)
        if timer is not None:
            context.window_manager.event_timer_remove(timer)
            self._timer = None

    def cancel(self, context):
        self._remove_timer(context)

    def execute(self, context):
        try:
            image_window = self.get_image_window(context)
            if not image_window:
                logger.error("No dedicated IMAGE_EDITOR window")
                self.report({"ERROR"}, bpy.app.translations.pgettext("No image window"))
                return {"CANCELLED"}
            if image_window:
                image = load_image(self.image_path)
                if image is None:
                    self.report({"ERROR"}, bpy.app.translations.pgettext("No image") + self.image_path)
                    return {"CANCELLED"}
                for area in image_window.screen.areas:
                    if area.type == "IMAGE_EDITOR":
                        for space in area.spaces:
                            if space.type == "IMAGE_EDITOR":
                                space.image = image
                                space.show_region_ui = True
                                region = next((item for item in area.regions if item.type == "UI"), None)
                                if region is None or region.active_panel_category == "UNSUPPORTED":
                                    self.run_count += 1
                                    if self.run_count > 20:  # 最多等待20次
                                        self.report({"ERROR"}, bpy.app.translations.pgettext("No image area"))
                                        return {"CANCELLED"}
                                    return {"RUNNING_MODAL"}
                                from ..ui.panel import AIStudioImagePanel
                                region.active_panel_category = AIStudioImagePanel.bl_category  # 设置活动面板
                                # with context.temp_override(window=image_window, area=area, region=region):
                                #     bpy.ops.image.view_all(**{"fit_view": True})
                                #     bpy.ops.image.view_all(fit_view=True)
                                return {"FINISHED"}
                self.report({"ERROR"}, bpy.app.translations.pgettext("No image area"))
        except Exception as e:
            logger.exception("open_image_in_new_window failed: %s", e)
            self.report({"ERROR"}, str(e.args))
        return {"CANCELLED"}


class RemoveHistory(bpy.types.Operator):
    bl_idname = "bas.remove_history"
    bl_label = "Remove History"
    bl_translation_context = OPS_TCTX

    index: bpy.props.IntProperty()

    def execute(self, context):
        oii = context.scene.blender_ai_studio_property
        index = self.index
        if not 0 <= index < len(oii.edit_history) or oii.edit_history[index].is_running:
            return {"CANCELLED"}
        oii.edit_history.remove(index)
        return {"FINISHED"}


class ClearHistory(bpy.types.Operator):
    bl_idname = "bas.clear_history"
    bl_label = "Clear All History"
    bl_description = "Clear All History"
    bl_translation_context = OPS_TCTX

    def invoke(self, context, event):
        return track_dialog(self, context.window_manager.invoke_confirm(self, event,
                                                     title=self.bl_description,
                                                     message="Are you sure you want to clear all history?"))

    def execute(self, context):
        aoo = context.scene.blender_ai_studio_property
        # 倒序删除, 避免正向遍历时索引错位
        for index in reversed(range(len(aoo.edit_history))):
            if not aoo.edit_history[index].is_running:
                aoo.edit_history.remove(index)
        if context.area:
            context.area.tag_redraw()
        return {"FINISHED"}
