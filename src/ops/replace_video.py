import bpy

from ..i18n import OPS_TCTX
from ..studio.core.asset_origin import decode_asset_origin, write_asset_origin
from ..utils.video_plane import import_video_as_plane


class ReplaceVideo(bpy.types.Operator):
    bl_idname = "bas.replace_video"
    bl_label = "Replace Video"
    bl_description = "Replace selected objects with imported video plane"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO"}

    filepath: bpy.props.StringProperty(subtype="FILE_PATH")
    origin_json: bpy.props.StringProperty(default="", options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return len(context.selected_objects)

    def execute(self, context: bpy.types.Context) -> set[str]:
        bpy.ops.ed.undo_push(message="Push Undo")
        origin = decode_asset_origin(self.origin_json)
        selected_objects = list(context.selected_objects)
        new_objects = []
        for obj in selected_objects:
            rep_video = import_video_as_plane(context, self.filepath)
            if not rep_video:
                self.report({"ERROR"}, bpy.app.translations.pgettext("Failed to import video as plane"))
                return {"CANCELLED"}
            write_asset_origin(rep_video, origin)
            rep_video.matrix_world = obj.matrix_world
            new_objects.append(rep_video)
            bpy.data.objects.remove(obj, do_unlink=True)
        if new_objects:
            bpy.ops.object.select_all(action="DESELECT")
            for obj in new_objects:
                obj.select_set(True)
            context.view_layer.objects.active = new_objects[0]
        return {"FINISHED"}
