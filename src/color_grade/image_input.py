from __future__ import annotations

from pathlib import Path

import bpy

from ..utils.render import get_comp_node_tree
from .preset import INPUT_IMAGE_NODE_NAME


def set_scene_resolution_from_image(scene: bpy.types.Scene, image: bpy.types.Image):
    try:
        w, h = image.size[:]
    except Exception:
        return
    if w and h:
        scene.render.resolution_x = int(w)
        scene.render.resolution_y = int(h)
        scene.render.resolution_percentage = 100


def ensure_render_layers_targets_scene(scene: bpy.types.Scene, tree: bpy.types.NodeTree) -> None:
    """Make sure Render Layers nodes reference the active scene/view layer.

    This avoids: 'Render Layers not selecting active scene' issues.
    """
    try:
        active_vl = scene.view_layers.active.name if getattr(scene.view_layers, "active", None) else scene.view_layers[0].name
    except Exception:
        active_vl = ""

    for n in tree.nodes:
        if getattr(n, "type", None) != "R_LAYERS":
            continue
        try:
            if hasattr(n, "scene"):
                n.scene = scene
        except Exception:
            pass
        # property name differs by version; try common ones.
        for attr in ("layer", "view_layer"):
            try:
                if active_vl and hasattr(n, attr):
                    setattr(n, attr, active_vl)
                    break
            except Exception:
                pass


def _rewire_render_layers_to_image_node(tree: bpy.types.NodeTree, img_node: bpy.types.Node) -> None:
    """At apply time, redirect Render Layers outputs to the input image node.

    We do not delete R_LAYERS nodes; only rewire existing outgoing links.
    """
    r_nodes = [n for n in tree.nodes if getattr(n, "type", None) == "R_LAYERS"]
    if not r_nodes:
        return

    img_out = img_node.outputs.get("Image")
    alpha_out = img_node.outputs.get("Alpha")
    if img_out is None:
        return

    for r in r_nodes:
        try:
            r.mute = True
        except Exception:
            pass

        # Image output links
        r_img = (
            r.outputs.get("Image")
            or r.outputs.get("Combined")
            or (r.outputs[0] if r.outputs else None)
        )
        if r_img:
            for l in list(r_img.links):
                try:
                    tree.links.new(l.to_socket, img_out)
                except Exception:
                    pass
                try:
                    tree.links.remove(l)
                except Exception:
                    pass

        # Alpha output links
        r_alpha = r.outputs.get("Alpha")
        if r_alpha and alpha_out:
            for l in list(r_alpha.links):
                try:
                    tree.links.new(l.to_socket, alpha_out)
                except Exception:
                    pass
                try:
                    tree.links.remove(l)
                except Exception:
                    pass


def _ensure_composite_viewer_not_blank(tree: bpy.types.NodeTree, img_node: bpy.types.Node) -> None:
    """Ensure final output node gets a valid (preferably adjusted) image input."""
    img_out = img_node.outputs.get("Image")
    alpha_out = img_node.outputs.get("Alpha")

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

    # Ensure output sink exists in both compositor systems:
    # - Blender <5: CompositorNodeComposite
    # - Blender >=5: NodeGroupOutput + interface output socket
    if bpy.app.version >= (5, 0):
        if group_output_node is None:
            try:
                group_output_node = tree.nodes.new("NodeGroupOutput")
                group_output_node.location = (200, 0)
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
                composite_node.location = (200, 0)
            except Exception:
                composite_node = None
    if viewer_node is None:
        try:
            viewer_node = tree.nodes.new("CompositorNodeViewer")
            viewer_node.location = (200, -200)
        except Exception:
            viewer_node = None

    source_out = img_out
    if source_out is None and viewer_node is not None:
        try:
            v_in = viewer_node.inputs.get("Image")
            if v_in and v_in.is_linked and v_in.links:
                source_out = v_in.links[0].from_socket
        except Exception:
            pass

    # Prefer the already-adjusted chain: if Viewer input is linked, use its source as final output.
    try:
        if viewer_node:
            v_in = viewer_node.inputs.get("Image")
            if v_in and v_in.is_linked and v_in.links:
                source_out = v_in.links[0].from_socket
    except Exception:
        pass

    def _is_color_input_socket(sock) -> bool:
        try:
            # NodeSocketColor usually maps to RGBA
            return getattr(sock, "type", "") == "RGBA"
        except Exception:
            return False

    def _pick_group_output_color_input(node: bpy.types.Node):
        # Prefer explicitly color-typed input
        try:
            for s in node.inputs:
                if _is_color_input_socket(s):
                    return s
        except Exception:
            pass
        # Try creating a color output interface socket and use the newly appended input.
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
        # If GROUP_OUTPUT has invalid existing links to non-color sockets, remove them.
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


def set_color_grade_input_image(scene: bpy.types.Scene, image_path: str) -> bpy.types.Image | None:
    p = Path(image_path)
    if not p.exists():
        return None
    image = bpy.data.images.load(p.as_posix(), check_existing=True)

    tree = get_comp_node_tree(scene)
    if not tree:
        return image

    # Ensure Render Layers nodes (if preset uses them) point to the active scene/viewlayer.
    ensure_render_layers_targets_scene(scene, tree)

    img_node = tree.nodes.get(INPUT_IMAGE_NODE_NAME)
    if img_node is None:
        # fallback: use first image node
        for n in tree.nodes:
            if n.type == "IMAGE":
                img_node = n
                break

    if img_node is None:
        img_node = tree.nodes.new("CompositorNodeImage")
        img_node.name = INPUT_IMAGE_NODE_NAME
        img_node.location = (-600, 0)

    try:
        img_node.image = image
    except Exception:
        pass

    # Apply stage: ensure graph consumes the source image (preserve original framing/alpha).
    _rewire_render_layers_to_image_node(tree, img_node)
    _ensure_composite_viewer_not_blank(tree, img_node)

    set_scene_resolution_from_image(scene, image)
    return image


def enable_viewport_compositor_preview_in_window(win: bpy.types.Window, mode: str = "ALWAYS"):
    """Enable compositor preview in VIEW_3D spaces for a specific window."""
    for area in win.screen.areas:
        if area.type != "VIEW_3D":
            continue
        for space in area.spaces:
            if space.type != "VIEW_3D":
                continue
            try:
                space.shading.use_compositor = mode
            except Exception:
                pass


def register():
    pass


def unregister():
    pass

