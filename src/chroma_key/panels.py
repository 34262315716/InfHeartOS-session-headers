from __future__ import annotations

import bpy
from bpy.app.translations import pgettext_iface as iface

from ..i18n.translations.zh_HANS import OPS_TCTX, PANEL_TCTX
from ..utils.render import get_comp_node_tree
from .properties import _find_color_key_node, _find_distance_matte_node
from .session import get_session


def _draw_color_key_node_props(layout: bpy.types.UILayout, ck: bpy.types.Node) -> None:
    for attr in ("color_hue", "color_saturation", "color_value"):
        if hasattr(ck, attr):
            try:
                layout.prop(ck, attr, slider=True)
            except Exception:
                pass
    if hasattr(ck, "color_hue"):
        return
    for sock_name in ("Hue", "Saturation", "Value"):
        sock = ck.inputs.get(sock_name) if hasattr(ck, "inputs") else None
        if sock is None or not hasattr(sock, "default_value"):
            continue
        try:
            layout.prop(sock, "default_value", text=sock_name, slider=True)
        except Exception:
            pass


def _draw_distance_matte_node_props(layout: bpy.types.UILayout, dm: bpy.types.Node) -> None:
    drawn = False
    for attr in ("tolerance", "falloff"):
        if hasattr(dm, attr):
            try:
                layout.prop(dm, attr, slider=True)
                drawn = True
            except Exception:
                pass
    if hasattr(dm, "inputs"):
        for sock in dm.inputs:
            if sock.is_linked:
                continue
            st = getattr(sock, "type", "")
            ident = (getattr(sock, "identifier", "") or "").lower()
            name_l = (sock.name or "").lower()
            if st == "VALUE":
                if any(k in ident or k in name_l for k in ("tolerance", "falloff", "distance")):
                    try:
                        layout.prop(sock, "default_value", text=sock.name, slider=True)
                        drawn = True
                    except Exception:
                        pass
            elif st == "RGBA":
                if any(k in ident or k in name_l for k in ("key", "color", "matte")):
                    try:
                        layout.prop(sock, "default_value", text=sock.name)
                        drawn = True
                    except Exception:
                        pass
    if not drawn and hasattr(dm, "inputs"):
        for sock in dm.inputs:
            if sock.is_linked or getattr(sock, "type", "") != "VALUE":
                continue
            ident = (getattr(sock, "identifier", "") or "").lower()
            if ident in ("tolerance", "falloff", "distance_max", "distance_min", "threshold"):
                try:
                    layout.prop(sock, "default_value", text=sock.name, slider=True)
                    drawn = True
                except Exception:
                    pass
    if hasattr(dm, "channel"):
        try:
            layout.prop(dm, "channel")
        except Exception:
            pass


class BAS_PT_ChromaKeyPanel(bpy.types.Panel):
    bl_idname = "BAS_PT_chroma_key"
    bl_label = "Chroma Key"
    bl_translation_context = PANEL_TCTX
    bl_space_type = "NODE_EDITOR"
    bl_region_type = "UI"
    bl_category = "InfHeartOS Chroma"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        s = get_session(context)
        if not s.active:
            return False
        work_scene = s.work_scene
        if not (work_scene and context.scene == work_scene):
            return False
        sd = context.space_data
        if getattr(sd, "type", None) != "NODE_EDITOR":
            return False
        return getattr(sd, "tree_type", None) == "CompositorNodeTree"

    def draw(self, context: bpy.types.Context):
        layout = self.layout
        row = layout.row(align=True)
        row.scale_y = 1.4
        row.operator("bas.chroma_key_apply", icon="RENDER_STILL")
        row.operator("bas.chroma_key_cancel", icon="CANCEL")
        layout.separator(factor=1.0)

        try:
            props = context.scene.bas_chroma_key_props
        except Exception:
            layout.label(text=iface("Chroma key properties unavailable", PANEL_TCTX))
            return

        pick_row = layout.row(align=True)
        pick_row.operator(
            "bas.chroma_key_pick_key_color",
            icon="EYEDROPPER",
            text=iface("Pick Key Color", OPS_TCTX),
        )

        col = layout.column(align=True)
        col.label(text=iface("Color Key", PANEL_TCTX))
        col.template_color_picker(props, "key_color", value_slider=True)

        tree = get_comp_node_tree(context.scene)
        ck = _find_color_key_node(tree) if tree else None
        dm = _find_distance_matte_node(tree) if tree else None
        if ck is not None:
            _draw_color_key_node_props(col, ck)
        else:
            col.label(text=iface("Color Key node not found", PANEL_TCTX))

        col.separator(factor=0.5)
        col.label(text=iface("Distance Matte", PANEL_TCTX))
        if dm is not None:
            _draw_distance_matte_node_props(col, dm)
        else:
            col.label(text=iface("Distance Matte node not found", PANEL_TCTX))


_CLASSES = (BAS_PT_ChromaKeyPanel,)
register_classes, unregister_classes = bpy.utils.register_classes_factory(_CLASSES)


def register():
    register_classes()


def unregister():
    unregister_classes()
