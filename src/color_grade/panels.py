from __future__ import annotations

import bpy

from .session import get_session
from .socket_visibility import input_is_visible
from ..utils.render import get_comp_node_tree


class BAS_PT_ColorGradePanel(bpy.types.Panel):
    bl_idname = "BAS_PT_color_grade"
    bl_label = "Color Grade"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "InfHeartOS Color"

    @classmethod
    def poll(cls, context: bpy.types.Context):
        s = get_session(context)
        if not s.active:
            return False
        work_scene = s.work_scene
        return bool(work_scene and context.scene == work_scene)

    def draw(self, context: bpy.types.Context):
        s = get_session(context)
        layout = self.layout

        row = layout.row(align=True)
        row.scale_y = 1.4
        row.operator("bas.color_grade_apply", icon="RENDER_STILL")
        row.operator("bas.color_grade_cancel", icon="CANCEL")
        layout.operator("bas.color_calibration")
        layout.separator(factor=1.5)

        tree = get_comp_node_tree(context.scene)
        if not tree:
            layout.label(text="No compositor node tree")
            return

        # Draw controls for labeled nodes only (Colorista style, but simplified).
        nodes = []
        for node in tree.nodes:
            if node.type in {"VIEWER", "R_LAYERS"}:
                continue
            if not node.label:
                continue
            if not getattr(node, "inputs", None):
                continue
            nodes.append(node)

        nodes.sort(key=lambda n: n.label)

        for node in nodes:
            if len(node.inputs) == 0:
                continue
            sockets = self.find_node_input(node)
            if len(sockets) == 0 and node.type == "GROUP":
                continue
            box = layout.box()
            row = box.row()
            row.prop(node, "ac_expand", icon="TRIA_DOWN" if node.ac_expand else "TRIA_RIGHT", text="", emboss=False)
            if node.type != "GROUP":
                row.label(text=node.name)
            elif node.node_tree:
                row.label(text=node.node_tree.name)
            if node.ac_expand is False:
                continue
            if bpy.app.version >= (4, 2):
                box.separator(type="LINE")
            else:
                box.separator()
            node.draw_buttons(context, box)  # Tips: 用户手动切换节点后会出现bug
            bbox = box
            for inp in sockets:
                if inp.name.startswith("——"):
                    bbox = box.box()
                    row = bbox.row()
                    row.alert = True
                    row.alignment = "CENTER"
                    row.label(text=inp.name)
                    continue
                bbox.template_node_view(get_comp_node_tree(context.scene), node, inp)

    def find_node_input(self, node) -> list[bpy.types.NodeSocket]:
        sockets = []
        for inp in node.inputs:
            if not input_is_visible(node, inp):
                continue
            sockets.append(inp)
        return sockets


_CLASSES = (BAS_PT_ColorGradePanel,)
register_classes, unregister_classes = bpy.utils.register_classes_factory(_CLASSES)


def register():
    register_classes()


def unregister():
    unregister_classes()
