from __future__ import annotations

import bpy

from ..i18n.translations.zh_HANS import OPS_TCTX
from ..studio.core.image_asset import ImageAsset, ImageAssetList
from ..utils.canvas_type import CANVAS_TYPE_VIDEO, get_canvas_type, is_canvas_object
from .image_edit_mode import _material_image_bindings
from .object_targets import collect_target_objects


def _is_draw_image_object(obj: bpy.types.Object | None) -> bool:
    return is_canvas_object(obj)


def _is_matting_object(obj: bpy.types.Object | None) -> bool:
    return (obj is not None and get_canvas_type(obj) != CANVAS_TYPE_VIDEO
            and bool(_material_image_bindings(obj)))


def _build_object_image_context(
        obj: bpy.types.Object | None,
) -> tuple[ImageAsset, int, ImageAssetList] | None:
    from .copy_material_image_to_clipboard import first_image_from_object_materials, _resolve_image_path

    if not obj:
        return None
    image = first_image_from_object_materials(obj)
    if not image:
        return None
    path = _resolve_image_path(image)
    if not path:
        return None

    images = ImageAssetList()
    images.append(ImageAsset(path=path))
    return images[0], 0, images


def _resolve_ai_studio_app(context: bpy.types.Context | None = None):
    from ..studio.panels.app import AIStudio

    if context is not None:
        return AIStudio.get_instance(context)
    apps = AIStudio.list_apps()
    if apps:
        return apps[0]
    return AIStudio.get_instance()


def _ensure_registry_tool(tool_name: str):
    from ..studio.image_tools.registry import ImageToolRegistry

    tool = ImageToolRegistry.get_tool(tool_name)
    if tool:
        return tool

    if tool_name == "remove_background":
        from ..studio.image_tools.remove_background_tool import RemoveBackgroundTool

        ImageToolRegistry.register(RemoveBackgroundTool())
        return ImageToolRegistry.get_tool(tool_name)

    if tool_name == "apply_to_world_environment":
        from ..studio.image_tools.apply_to_world_environment_tool import ApplyToWorldEnvironmentTool

        ImageToolRegistry.register(ApplyToWorldEnvironmentTool())
        return ImageToolRegistry.get_tool(tool_name)

    return None


class BAS_OT_canvas_remove_background(bpy.types.Operator):
    bl_idname = "bas.canvas_remove_background"
    bl_label = "Remove BG"
    bl_description = "Remove background from canvas image"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return bool(collect_target_objects(context, _is_matting_object))

    def execute(self, context: bpy.types.Context) -> set[str]:
        obj = context.active_object if _is_matting_object(context.active_object) else None
        if obj is None:
            targets = collect_target_objects(context, _is_matting_object)
            obj = targets[0] if targets else None
        if obj is None:
            self.report({"ERROR"}, bpy.app.translations.pgettext("No active draw image object"))
            return {"CANCELLED"}

        if obj is context.active_object:
            opened = bpy.ops.bas.image_edit_mode(start_matting=True)
        else:
            with context.temp_override(active_object=obj, object=obj):
                opened = bpy.ops.bas.image_edit_mode(start_matting=True)
        if "FINISHED" not in opened:
            return {"CANCELLED"}
        return {"FINISHED"}


class BAS_OT_canvas_apply_to_world_environment(bpy.types.Operator):
    bl_idname = "bas.canvas_apply_to_world_environment"
    bl_label = "Apply to World"
    bl_description = "Apply canvas image as HDRI to world environment"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return bool(collect_target_objects(context, _is_draw_image_object))

    def execute(self, context: bpy.types.Context):
        tool = _ensure_registry_tool("apply_to_world_environment")
        if not tool:
            self.report({"ERROR"}, bpy.app.translations.pgettext("Failed to apply image to world environment"))
            return {"CANCELLED"}

        app = _resolve_ai_studio_app()
        if not app:
            self.report({"ERROR"}, bpy.app.translations.pgettext("InfHeartOS is unavailable"))
            return {"CANCELLED"}

        obj = context.active_object if _is_draw_image_object(context.active_object) else None
        if obj is None:
            targets = collect_target_objects(context, _is_draw_image_object)
            obj = targets[0] if targets else None
        if obj is None:
            self.report({"ERROR"}, bpy.app.translations.pgettext("No active draw image object"))
            return {"CANCELLED"}

        tool_context = _build_object_image_context(obj)
        if not tool_context:
            self.report({"ERROR"}, bpy.app.translations.pgettext("No image texture found in materials"))
            return {"CANCELLED"}

        tool.execute(*tool_context, app)
        return {"FINISHED"}
