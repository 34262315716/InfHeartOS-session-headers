from __future__ import annotations

from pathlib import Path

import bpy

from .dominant_color import apply_dominant_key_color_from_image
from .preset import COLOR_KEY_NODE_NAME, DIST_MATTE_NODE_NAME, INPUT_IMAGE_NODE_NAME
from .properties import _is_distance_matte_node
from ..utils.render import get_comp_node_tree

# 输出端节点（合成 / 组输出 / 查看器）放在画布右侧远端，避免与抠像主链挤在同一视野。
_CHROMA_KEY_SINK_BASE_X = -44000.0
_CHROMA_KEY_SINK_BASE_Y = -50000.0
_CHROMA_KEY_SINK_STEP_Y = -260.0


def _relayout_chroma_key_sink_nodes_off_screen(tree: bpy.types.NodeTree) -> None:
    x = _CHROMA_KEY_SINK_BASE_X
    y = _CHROMA_KEY_SINK_BASE_Y
    for n in tree.nodes:
        try:
            n.location = (x, y)
            y += _CHROMA_KEY_SINK_STEP_Y
        except Exception:
            pass


def set_scene_resolution_from_image(scene: bpy.types.Scene, image: bpy.types.Image) -> None:
    try:
        w, h = image.size[:]
    except Exception:
        return
    if w and h:
        scene.render.resolution_x = int(w)
        scene.render.resolution_y = int(h)
        scene.render.resolution_percentage = 100


def wire_chroma_key_sink_nodes(tree: bpy.types.NodeTree, source_node: bpy.types.Node) -> None:
    """Connect Keying (or similar) outputs to Composite / GroupOutput / Viewer."""
    img_out = source_node.outputs.get("Image")
    alpha_out = source_node.outputs.get("Alpha")

    composite_node = None
    group_output_node = None
    viewer_node = None
    for n in tree.nodes:
        if getattr(n, "type", None) == "COMPOSITE":
            composite_node = n
        elif getattr(n, "type", None) == "GROUP_OUTPUT":
            group_output_node = n
        elif getattr(n, "type", None) == "VIEWER":
            viewer_node = n

    if bpy.app.version >= (5, 0):
        if group_output_node is None:
            try:
                group_output_node = tree.nodes.new("NodeGroupOutput")
                group_output_node.location = (400, 0)
            except Exception:
                group_output_node = None
        try:
            if group_output_node and len(group_output_node.inputs) == 0:
                tree.interface.new_socket(name="Output", in_out="OUTPUT", socket_type="NodeSocketColor")
        except Exception:
            pass
    else:
        if composite_node is None:
            try:
                composite_node = tree.nodes.new("CompositorNodeComposite")
                composite_node.location = (400, 0)
            except Exception:
                composite_node = None
    if viewer_node is None:
        try:
            viewer_node = tree.nodes.new("CompositorNodeViewer")
            viewer_node.location = (400, -200)
        except Exception:
            viewer_node = None

    source_out = img_out
    try:
        if viewer_node:
            v_in = viewer_node.inputs.get("Image")
            if v_in and v_in.is_linked and v_in.links:
                source_out = v_in.links[0].from_socket
    except Exception:
        pass

    def _is_color_input_socket(sock) -> bool:
        try:
            return getattr(sock, "type", "") == "RGBA"
        except Exception:
            return False

    def _pick_group_output_color_input(node: bpy.types.Node):
        try:
            for s in node.inputs:
                if _is_color_input_socket(s):
                    return s
        except Exception:
            pass
        try:
            tree.interface.new_socket(name="Output", in_out="OUTPUT", socket_type="NodeSocketColor")
            for s in node.inputs:
                if _is_color_input_socket(s):
                    return s
        except Exception:
            pass
        return None

    for n in tree.nodes:
        ntype = getattr(n, "type", None)
        if ntype not in {"COMPOSITE", "VIEWER", "GROUP_OUTPUT"}:
            continue
        in_img = None
        if hasattr(n, "inputs"):
            if ntype == "GROUP_OUTPUT":
                in_img = _pick_group_output_color_input(n)
            else:
                in_img = n.inputs.get("Image")
        if in_img and not in_img.is_linked and source_out is not None:
            try:
                tree.links.new(in_img, source_out)
            except Exception:
                pass
        if ntype == "GROUP_OUTPUT":
            try:
                for s in n.inputs:
                    if _is_color_input_socket(s):
                        continue
                    for l in list(s.links):
                        try:
                            tree.links.remove(l)
                        except Exception:
                            pass
            except Exception:
                pass
        in_alpha = n.inputs.get("Alpha") if hasattr(n, "inputs") else None
        if in_alpha and alpha_out and not in_alpha.is_linked:
            try:
                tree.links.new(in_alpha, alpha_out)
            except Exception:
                pass

    _relayout_chroma_key_sink_nodes_off_screen(tree)


def set_chroma_key_input_image(scene: bpy.types.Scene, image_path: str) -> bpy.types.Image | None:
    p = Path(image_path)
    if not p.exists():
        return None
    image = bpy.data.images.load(p.as_posix(), check_existing=True)

    tree = get_comp_node_tree(scene)
    if not tree:
        return image

    img_node = tree.nodes.get(INPUT_IMAGE_NODE_NAME)
    if img_node is None:
        for n in tree.nodes:
            if n.type == "IMAGE":
                img_node = n
                break
    if img_node is None:
        img_node = tree.nodes.new("CompositorNodeImage")
        img_node.name = INPUT_IMAGE_NODE_NAME
        img_node.location = (-700, 0)

    try:
        img_node.image = image
    except Exception:
        pass

    color_key = tree.nodes.get(COLOR_KEY_NODE_NAME)
    if color_key is None:
        for n in tree.nodes:
            if getattr(n, "bl_idname", "") in ("CompositorNodeColorMatte", "CompositorNodeColorKey"):
                color_key = n
                break
    if color_key:
        img_out = img_node.outputs.get("Image")
        key_in = color_key.inputs.get("Image")
        if img_out and key_in and not key_in.is_linked:
            try:
                tree.links.new(key_in, img_out)
            except Exception:
                pass
        sink = tree.nodes.get(DIST_MATTE_NODE_NAME)
        if sink is None:
            for n in tree.nodes:
                if _is_distance_matte_node(n):
                    sink = n
                    break
        if sink:
            wire_chroma_key_sink_nodes(tree, sink)

    set_scene_resolution_from_image(scene, image)
    try:
        apply_dominant_key_color_from_image(scene, image)
    except Exception:
        pass
    return image


def register():
    pass


def unregister():
    pass
