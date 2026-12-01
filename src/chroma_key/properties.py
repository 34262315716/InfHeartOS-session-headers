from __future__ import annotations

import bpy

from .preset import COLOR_KEY_NODE_NAME, DIST_MATTE_NODE_NAME
from ..i18n.translations.zh_HANS import PROP_TCTX
from ..utils.render import get_comp_node_tree


def _is_distance_matte_node(n: bpy.types.Node | None) -> bool:
    if n is None:
        return False
    if getattr(n, "bl_idname", "") == "CompositorNodeDistanceMatte":
        return True
    return getattr(n, "type", None) == "DIST_MATTE"


def _find_color_key_node(tree: bpy.types.NodeTree) -> bpy.types.Node | None:
    n = tree.nodes.get(COLOR_KEY_NODE_NAME)
    if n is not None and getattr(n, "bl_idname", "") in ("CompositorNodeColorMatte", "CompositorNodeColorKey"):
        return n
    return None


def _find_distance_matte_node(tree: bpy.types.NodeTree) -> bpy.types.Node | None:
    n = tree.nodes.get(DIST_MATTE_NODE_NAME)
    if _is_distance_matte_node(n):
        return n
    for node in tree.nodes:
        if _is_distance_matte_node(node):
            return node
    return None


def _set_rgba_socket_default(node: bpy.types.Node, rgba: tuple[float, float, float, float]) -> None:
    if not hasattr(node, "inputs"):
        return
    for sock_name in ("Key Color", "Key", "Color"):
        sock = node.inputs.get(sock_name)
        if sock is None or getattr(sock, "type", "") != "RGBA":
            continue
        try:
            sock.default_value = rgba
            return
        except Exception:
            continue


def _try_set_input_float(node: bpy.types.Node, names: tuple[str, ...], value: float) -> bool:
    for sock_name in names:
        sock = node.inputs.get(sock_name)
        if sock is None or not hasattr(sock, "default_value"):
            continue
        try:
            dv = sock.default_value
            if isinstance(dv, (float, int)):
                sock.default_value = float(value)
                return True
        except Exception:
            continue
    return False


def _sync_chroma_key_nodes_from_props(scene: bpy.types.Scene) -> None:
    """Push scene `key_color` into compositor key / distance nodes only."""
    tree = get_comp_node_tree(scene)
    if not tree:
        return
    try:
        props = scene.bas_chroma_key_props
    except Exception:
        return
    ck = _find_color_key_node(tree)
    dm = _find_distance_matte_node(tree)
    rgba = (*props.key_color[:3], 1.0)
    if ck:
        _set_rgba_socket_default(ck, rgba)
    if dm:
        _set_rgba_socket_default(dm, rgba)


def apply_chroma_key_node_preset_defaults(tree: bpy.types.NodeTree) -> None:
    """Default hue/sat/value and distance matte on a newly built graph (node RNA, not scene props)."""
    ck = _find_color_key_node(tree)
    dm = _find_distance_matte_node(tree)
    if ck:
        for attr, val in (("color_hue", 0.12), ("color_saturation", 0.2), ("color_value", 0.2)):
            if hasattr(ck, attr):
                try:
                    setattr(ck, attr, float(val))
                except Exception:
                    pass
        if not hasattr(ck, "color_hue"):
            _try_set_input_float(ck, ("Hue",), 0.12)
            _try_set_input_float(ck, ("Saturation",), 0.2)
            _try_set_input_float(ck, ("Value",), 0.2)
    if dm:
        for attr, val in (("tolerance", 0.25), ("falloff", 0.08)):
            if hasattr(dm, attr):
                try:
                    setattr(dm, attr, float(val))
                except Exception:
                    pass
        if not (hasattr(dm, "tolerance") or hasattr(dm, "falloff")):
            _try_set_input_float(dm, ("Tolerance", "tolerance"), 0.25)
            _try_set_input_float(dm, ("Falloff", "falloff"), 0.08)
        if hasattr(dm, "channel"):
            try:
                dm.channel = "RGB"
            except Exception:
                pass


def _update_chroma_key_props(self: bpy.types.PropertyGroup, _context: bpy.types.Context) -> None:
    """Named callbacks only: lambdas break after reload (.blend RNA) with NameError."""
    _sync_chroma_key_nodes_from_props(self.id_data)


class BAS_ChromaKeyProps(bpy.types.PropertyGroup):
    key_color: bpy.props.FloatVectorProperty(
        name="Key Color",
        subtype="COLOR",
        size=3,
        min=0.0,
        max=1.0,
        default=(0.0, 1.0, 0.0),
        translation_context=PROP_TCTX,
        update=_update_chroma_key_props,
    )


class BAS_ChromaKeySession(bpy.types.PropertyGroup):
    active: bpy.props.BoolProperty(default=False)
    image_path: bpy.props.StringProperty(default="", subtype="FILE_PATH")
    original_scene: bpy.props.PointerProperty(type=bpy.types.Scene)
    work_scene: bpy.props.PointerProperty(type=bpy.types.Scene)
    original_window_key: bpy.props.StringProperty(default="")
    session_window_key: bpy.props.StringProperty(default="")


_CLASSES = (
    BAS_ChromaKeyProps,
    BAS_ChromaKeySession,
)
register_classes, unregister_classes = bpy.utils.register_classes_factory(_CLASSES)


def register():
    register_classes()
    bpy.types.WindowManager.bas_chroma_key_session = bpy.props.PointerProperty(type=BAS_ChromaKeySession)
    bpy.types.Scene.bas_chroma_key_props = bpy.props.PointerProperty(type=BAS_ChromaKeyProps)


def unregister():
    del bpy.types.Scene.bas_chroma_key_props
    del bpy.types.WindowManager.bas_chroma_key_session
    unregister_classes()
