import bpy
from mathutils import Matrix, Vector

from ..i18n import OPS_TCTX
from ..logger import logger
from ..studio.core.asset_list import MediaType
from ..studio.core.exception import TranslatableExceptionMixin
from ..studio.core.media_formats import MEDIA_FORMATS
from ..studio.core.model_import import _import_model_objects
from ..studio.core.asset_origin import decode_asset_origin, write_asset_origin
from ..utils.ground_place import clamp_objects_to_ground
from ..utils.move_event import MoveEvent
from ..utils.ime_event import is_ime_event


_MODEL_FILTER_GLOB = ";".join(
    f"*{suffix}"
    for suffix in sorted(MEDIA_FORMATS.extensions(MediaType.MODEL, capability="scene_import"))
) + ";"


class ImportAndDragModel(MoveEvent, bpy.types.Operator):
    """Import model file and immediately enter drag mode"""

    bl_idname = "bas.import_and_drag_model"
    bl_label = "Import & Place Model"
    bl_description = "Import model file, then drag to place it"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    filepath: bpy.props.StringProperty(subtype="FILE_PATH",
                                       options={"HIDDEN"},
                                       )
    filter_glob: bpy.props.StringProperty(default=_MODEL_FILTER_GLOB, options={"HIDDEN"})
    origin_json: bpy.props.StringProperty(default="", options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        return context.area and context.area.type == "VIEW_3D"

    @property
    def _rotate(self):
        return getattr(self, "_group_rotate", 0.0)

    @_rotate.setter
    def _rotate(self, value):
        self._group_rotate = value

    @property
    def _z_offset(self):
        return getattr(self, "_group_z_offset", 0.0)

    @_z_offset.setter
    def _z_offset(self, value):
        self._group_z_offset = value

    def invoke(self, context, event):
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context: bpy.types.Context) -> set[str]:
        try:
            imported_objects = _import_model_objects(
                self.filepath,
                context=context,
            )
        except Exception as error:
            # 根因必须落日志; 气泡/报告尽量给出可行动的具体原因。
            logger.exception("Import model failed: %s", self.filepath)
            if isinstance(error, TranslatableExceptionMixin):
                message = error.format_message(bpy.app.translations.pgettext)
            else:
                message = bpy.app.translations.pgettext("Failed to import model")
            self.report({"ERROR"}, message)
            return {"CANCELLED"}

        if not imported_objects:
            self.report({"ERROR"}, bpy.app.translations.pgettext("No objects were imported"))
            return {"CANCELLED"}

        origin = decode_asset_origin(self.origin_json)
        for obj in imported_objects:
            write_asset_origin(obj, origin, recursive=False)
        self.imported_objects = imported_objects
        self.anchor_obj = context.view_layer.objects.active or imported_objects[0]
        self.obj = self.anchor_obj
        bpy.ops.object.select_all(action="DESELECT")
        for obj in imported_objects:
            obj.select_set(True)
        context.view_layer.objects.active = self.anchor_obj
        self._rotate = 0.0
        self._z_offset = 0.0

        self.ori_matrices = {obj: obj.matrix_world.copy() for obj in imported_objects}
        self.ori_anchor_matrix = self.anchor_obj.matrix_world.copy()
        self.ori_anchor_quat = self.ori_anchor_matrix.to_quaternion()
        self.ori_rotate = self._rotate
        self.ori_z_offset = self._z_offset
        self._init_alignment(context)
        self.z_mode = False
        self._cursor_hit_center = None
        self._cursor_hit_normal = Vector((0, 0, 1))
        self._cursor_draw_handler = None

        window = getattr(context, "window", None)
        if window is None:
            return {"FINISHED"}
        try:
            context.window_manager.modal_handler_add(self)
        except Exception:
            return {"FINISHED"}
        window.cursor_set("SCROLL_XY")
        self._add_cursor_handler()
        return {"RUNNING_MODAL"}

    def apply_move(self, context, event):
        ground_enabled = self._get_ground_place()

        objects = tuple(self.imported_objects)
        rest = self._resolve_rest(context, event, objects)
        base_loc = self._pushed(rest, rest.location, objects)
        surface_normal = rest.normal

        self._cursor_hit_center = base_loc.copy()
        self._cursor_hit_normal = surface_normal.copy()

        up = Vector((0, 0, 1))
        align_quat = up.rotation_difference(surface_normal)
        align_axis = align_quat @ up
        mouse_rot = Matrix.Rotation(self._rotate, 4, align_axis)
        target_rot = (mouse_rot.to_3x3() @ align_quat.to_matrix()).to_4x4()

        ori_anchor_loc = self.ori_anchor_matrix.translation
        target_anchor_loc = base_loc + surface_normal * self._z_offset

        target_anchor_rot = target_rot.to_quaternion()
        rotation_delta = target_anchor_rot @ self.ori_anchor_quat.inverted()

        for obj in self.imported_objects:
            ori = self.ori_matrices[obj]
            rel = ori.translation - ori_anchor_loc
            obj.location = target_anchor_loc + rotation_delta @ rel
            obj.rotation_euler = (rotation_delta @ ori.to_quaternion()).to_euler()

        if ground_enabled:
            clamp_objects_to_ground(self.imported_objects)

    def modal(self, context, event):
        if is_ime_event(event):
            # 输入法内部事件没有公开的 Event.type, 读取会刷 RNA 警告
            return {"PASS_THROUGH"}
        result = self.drag_modal(context, event)
        if result:
            return result

        if event.type in {"RIGHTMOUSE", "ESC"}:
            for obj in self.imported_objects:
                bpy.data.objects.remove(obj, do_unlink=True)
            self.finish_drag(context)
            return {"CANCELLED"}

        return {"RUNNING_MODAL"}
