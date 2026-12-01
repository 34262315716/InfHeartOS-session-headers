import bpy

from ..config.whiteboard_presets import WHITEBOARD_PRESETS
from ..i18n import OPS_TCTX, PROP_TCTX
from ..utils.canvas_type import CANVAS_TYPE_WHITEBOARD, set_canvas_type
from ..utils.image_plane import adjust_image_plane
from ..utils.material_alpha import apply_renderer_material_settings, build_alpha_mix_material_nodes
from ..utils.move_event import MoveEvent
from ..utils.ime_event import is_ime_event


def _preset_items(_self, _context):
    return [(key, value["name"], value["name"]) for key, value in WHITEBOARD_PRESETS.items()]


def _create_transparent_image(preset_key: str, pixel_size: tuple[int, int]) -> bpy.types.Image:
    width = max(int(pixel_size[0]), 1)
    height = max(int(pixel_size[1]), 1)
    image_name = f"BAS_Whiteboard_{preset_key}_{width}x{height}"

    image = bpy.data.images.new(name=image_name, width=width, height=height, alpha=True)
    image.use_fake_user = True

    if image.size[0] != width or image.size[1] != height:
        image.scale(width, height)

    image.generated_color = (0, 0, 0, 0)
    image.pixels = [0] * (width * height * 4)
    image.update()
    return image


def _create_whiteboard_mesh(mesh_name: str, width_m: float, height_m: float) -> bpy.types.Mesh:
    """与 import 图片平面相同的 XY 四边形顶点顺序，便于 adjust_image_plane + MoveEvent 放置。"""
    half_w = width_m * 0.5
    half_h = height_m * 0.5
    mesh = bpy.data.meshes.new(mesh_name)
    vertices = [
        (-half_w, -half_h, 0.0),
        (half_w, -half_h, 0.0),
        (half_w, half_h, 0.0),
        (-half_w, half_h, 0.0),
    ]
    mesh.from_pydata(vertices, [], [(0, 1, 2, 3)])
    mesh.update()

    uv_layer = mesh.uv_layers.new(name="UVMap")
    uv_coords = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    for loop_index, loop in enumerate(mesh.loops):
        uv_layer.data[loop_index].uv = uv_coords[loop.vertex_index]
    return mesh


def _create_whiteboard_material(context: bpy.types.Context, image: bpy.types.Image,
                                preset_name: str) -> bpy.types.Material:
    material_name = f"BAS_Whiteboard_{preset_name.replace(':', '_')}"
    material = bpy.data.materials.new(material_name)
    apply_renderer_material_settings(material, context)
    build_alpha_mix_material_nodes(material, image, uv_layer_name="UVMap")
    return material


class BAS_OT_add_whiteboard(MoveEvent, bpy.types.Operator):
    bl_idname = "bas.add_whiteboard"
    bl_label = "Add Whiteboard"
    bl_description = "Add a whiteboard mesh with preset ratio"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO"}

    preset_key: bpy.props.EnumProperty(name="Preset", items=_preset_items, translation_context=PROP_TCTX)

    @classmethod
    def poll(cls, context):
        return context.area and context.area.type == "VIEW_3D"

    def execute(self, context):
        preset = WHITEBOARD_PRESETS.get(self.preset_key)
        if preset is None:
            self.report({"ERROR"}, bpy.app.translations.pgettext("Invalid whiteboard preset"))
            return {"CANCELLED"}

        width_m, height_m = preset["physical_size"]
        width_m = float(width_m) / 100.0
        height_m = float(height_m) / 100.0
        mesh = _create_whiteboard_mesh(
            mesh_name=f"BAS_WhiteboardMesh_{preset['name'].replace(':', '_')}",
            width_m=width_m,
            height_m=height_m,
        )

        obj = bpy.data.objects.new(f"Whiteboard_{preset['name'].replace(':', '_')}", mesh)
        collection = context.collection or context.scene.collection
        collection.objects.link(obj)
        obj.show_bounds = True
        obj.display_bounds_type = "BOX"

        image = _create_transparent_image(self.preset_key, preset["pixel_size"])
        material = _create_whiteboard_material(context, image, preset["name"])
        if len(obj.material_slots) == 0:
            obj.data.materials.append(material)
        else:
            obj.material_slots[0].material = material

        bpy.ops.object.select_all("EXEC_DEFAULT", action="DESELECT")
        context.view_layer.objects.active = obj
        obj.select_set(True)
        adjust_image_plane(context, obj)
        set_canvas_type(obj, CANVAS_TYPE_WHITEBOARD)
        context.view_layer.update()

        # with context.temp_override(object=obj, selected_objects=[obj,], active_object=obj):
        #     bpy.ops.bas.drag_image("INVOKE_DEFAULT")
        # return {"FINISHED"}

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
            self.restore_drag(context)
            return {"CANCELLED"}

        return {"RUNNING_MODAL"}
