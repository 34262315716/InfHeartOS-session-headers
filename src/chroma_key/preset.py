from __future__ import annotations

import bpy

from ..utils.render import ensure_comp_node_tree, get_comp_node_tree

INPUT_IMAGE_NODE_NAME = "BAS_ChromaKeyInputImage"
COLOR_KEY_NODE_NAME = "BAS_ColorKey"
DIST_MATTE_NODE_NAME = "BAS_DistanceMatte"


def _distance_matte_node_ok(n: bpy.types.Node | None) -> bool:
    if n is None:
        return False
    if getattr(n, "bl_idname", "") == "CompositorNodeDistanceMatte":
        return True
    return getattr(n, "type", None) == "DIST_MATTE"


def _graph_ready(tree: bpy.types.NodeTree) -> bool:
    img = tree.nodes.get(INPUT_IMAGE_NODE_NAME)
    ck = tree.nodes.get(COLOR_KEY_NODE_NAME)
    dm = tree.nodes.get(DIST_MATTE_NODE_NAME)
    if not (img and ck and dm):
        return False
    return (
            getattr(img, "bl_idname", "") == "CompositorNodeImage"
            and getattr(ck, "bl_idname", "") in ("CompositorNodeColorMatte", "CompositorNodeColorKey")
            and _distance_matte_node_ok(dm)
    )


def ensure_chroma_key_compositor(scene: bpy.types.Scene) -> bool:
    """Build Image -> Color Key -> Distance Matte compositor chain."""
    ensure_comp_node_tree(scene)
    tree = get_comp_node_tree(scene)
    if not tree:
        return False
    if _graph_ready(tree):
        return True

    tree.nodes.clear()

    try:
        img = tree.nodes.new("CompositorNodeImage")
    except Exception:
        return False
    img.name = INPUT_IMAGE_NODE_NAME
    img.location = (-820, 0)

    color_key = None
    for _bl in ("CompositorNodeColorMatte", "CompositorNodeColorKey"):
        try:
            color_key = tree.nodes.new(_bl)
            break
        except Exception:
            continue
    if color_key is None:
        return False
    color_key.name = COLOR_KEY_NODE_NAME
    color_key.location = (-460, 0)

    try:
        dist = tree.nodes.new("CompositorNodeDistanceMatte")
    except Exception:
        return False
    dist.name = DIST_MATTE_NODE_NAME
    dist.location = (-120, 0)

    img_out = img.outputs.get("Image")
    ck_in = color_key.inputs.get("Image")
    ck_out = color_key.outputs.get("Image")
    dm_in = dist.inputs.get("Image")
    if img_out and ck_in:
        try:
            tree.links.new(ck_in, img_out)
        except Exception:
            pass
    if ck_out and dm_in:
        try:
            tree.links.new(dm_in, ck_out)
        except Exception:
            pass

    from .image_input import wire_chroma_key_sink_nodes

    wire_chroma_key_sink_nodes(tree, dist)

    try:
        from .properties import _sync_chroma_key_nodes_from_props, apply_chroma_key_node_preset_defaults

        apply_chroma_key_node_preset_defaults(tree)
        p = scene.bas_chroma_key_props
        p.key_color = (0.0, 1.0, 0.0)
        _sync_chroma_key_nodes_from_props(scene)
    except Exception:
        pass

    return True


def set_chroma_key_keying_muted(scene: bpy.types.Scene | None, muted: bool) -> bool:
    """Mute Color Key + Distance Matte (raw plate) or restore for preview."""
    if scene is None:
        return False
    tree = get_comp_node_tree(scene)
    if not tree:
        return False
    changed = False
    for name in (COLOR_KEY_NODE_NAME, DIST_MATTE_NODE_NAME):
        n = tree.nodes.get(name)
        if n is None:
            continue
        try:
            n.mute = bool(muted)
            changed = True
        except Exception:
            continue
    if changed:
        try:
            for win in bpy.context.window_manager.windows:
                if getattr(win, "scene", None) != scene:
                    continue
                for area in win.screen.areas:
                    if area.type == "NODE_EDITOR":
                        area.tag_redraw()
        except Exception:
            pass
    return changed


def register():
    pass


def unregister():
    pass
