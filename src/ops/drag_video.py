import bpy

from ..i18n import OPS_TCTX
from ..studio.core.asset_list import MediaType
from ..studio.core.media_formats import MEDIA_FORMATS
from ..studio.core.asset_origin import decode_asset_origin, write_asset_origin
from ..utils.move_event import MoveEvent
from ..utils.video_plane import import_video_as_plane
from ..utils.ime_event import is_ime_event


_VIDEO_FILTER_GLOB = ";".join(
    f"*{suffix}"
    for suffix in sorted(
        MEDIA_FORMATS.extensions(MediaType.VIDEO, capability="scene_import")
    )
) + ";"


class ImportAndDragVideo(MoveEvent, bpy.types.Operator):
    """Import video as mesh plane and immediately enter drag mode"""
    bl_idname = "bas.import_and_drag_video"
    bl_label = "Import & Place Video"
    bl_description = "Import video as plane, then drag to place it"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    filepath: bpy.props.StringProperty(subtype="FILE_PATH", options={"HIDDEN"})
    origin_json: bpy.props.StringProperty(default="", options={"HIDDEN", "SKIP_SAVE"})
    filter_glob: bpy.props.StringProperty(
        default=_VIDEO_FILTER_GLOB,
        options={"HIDDEN"},
    )

    @classmethod
    def poll(cls, context):
        return context.area and context.area.type == "VIEW_3D"

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        obj = import_video_as_plane(context, self.filepath)
        if not obj:
            self.report({"ERROR"}, bpy.app.translations.pgettext("Failed to import video as plane"))
            return {"CANCELLED"}

        write_asset_origin(obj, decode_asset_origin(self.origin_json))
        context.view_layer.objects.active = obj
        obj.select_set(True)

        self._rotate = 0.0
        self._z_offset = 0.0
        if not self.start_drag(context, obj):
            return {"FINISHED"}
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if is_ime_event(event):
            # 输入法内部事件没有公开的 Event.type, 读取会刷 RNA 警告
            return {"PASS_THROUGH"}
        result = self.drag_modal(context, event)
        if result:
            return result

        if event.type in {"RIGHTMOUSE", "ESC"}:
            bpy.data.objects.remove(self.obj, do_unlink=True)
            self.finish_drag(context)
            return {"CANCELLED"}

        return {"RUNNING_MODAL"}
