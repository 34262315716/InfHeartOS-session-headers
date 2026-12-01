import bpy

from ..i18n import OPS_TCTX
from ..utils import get_temp_folder
from ..utils.image_clipboard import get_clipboard_image
from ..utils.image_plane import build_image_plane_from_image
from ..utils.move_event import MoveEvent
from ..utils.ime_event import is_ime_event


class BAS_OT_canvas_from_clipboard(MoveEvent, bpy.types.Operator):
    bl_idname = "bas.canvas_from_clipboard"
    bl_label = "Clipboard -> Canvas"
    bl_description = "Create canvas from clipboard image"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return bool(context.area and context.area.type == "VIEW_3D")

    def execute(self, context: bpy.types.Context):
        try:
            save_dir = get_temp_folder(prefix="clipboard_canvas")
        except PermissionError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}

        image = get_clipboard_image(save_dir)
        if not image:
            self.report({"ERROR"}, bpy.app.translations.pgettext("Clipboard has no image or paste failed"))
            return {"CANCELLED"}

        obj = build_image_plane_from_image(context, image)
        context.view_layer.objects.active = obj
        obj.select_set(True)

        self._rotate = 0.0
        self._z_offset = 0.0
        if not self.start_drag(context, obj):
            # redo/无窗口上下文: 画板已创建, 跳过拖拽跟随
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
