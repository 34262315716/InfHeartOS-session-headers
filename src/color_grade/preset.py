from __future__ import annotations

from pathlib import Path
import re

import bpy

from ..logger import logger
from ..utils.render import ensure_comp_node_tree, get_comp_node_tree
from .resource_paths import resolve_default_blend_path


MAIN_GROUP_NODE_NAME = "Basic adjustment nodes for colorists"
INPUT_IMAGE_NODE_NAME = "BAS_ColorGradeInputImage"


def _socket_by_identifier(sockets, identifier):
    return next((socket for socket in sockets if socket.identifier == identifier), None)


def _copy_node_properties(nf: bpy.types.Node, nt: bpy.types.Node):
    if nt.type == "GROUP":
        try:
            nt.node_tree = nf.node_tree
        except Exception:
            pass
    try:
        bpy.context.view_layer.update()
    except Exception:
        pass
    for prop_name in nf.bl_rna.properties.keys():
        if nt.type == "GROUP" and prop_name == "node_tree":
            continue
        try:
            setattr(nt, prop_name, getattr(nf, prop_name))
        except (AttributeError, TypeError):
            pass
    for inp in getattr(nf, "inputs", []):
        target = _socket_by_identifier(nt.inputs, inp.identifier)
        if target is None:
            continue
        try:
            target.default_value = inp.default_value
        except Exception:
            pass


def _copy_node_tree_drivers(sf_tree: bpy.types.NodeTree, st_tree: bpy.types.NodeTree):
    if not sf_tree or not st_tree:
        return
    if not getattr(sf_tree, "animation_data", None):
        return
    if not getattr(st_tree, "animation_data", None):
        try:
            st_tree.animation_data_create()
        except Exception:
            return
    for driver in sf_tree.animation_data.drivers:
        try:
            st_tree.animation_data.drivers.from_existing(src_driver=driver)
        except Exception:
            # Some drivers may not be copyable if they reference missing data.
            pass


def _copy_comp_node_tree(sf: bpy.types.Scene, st: bpy.types.Scene):
    """Transfer the complete tree on 5.x; copy the embedded tree on 4.x."""
    sf_tree = get_comp_node_tree(sf)
    if sf_tree is None:
        raise ValueError("Colorista preset has no compositor tree")
    if bpy.app.version >= (5, 0):
        old_tree = get_comp_node_tree(st)
        st.compositing_node_group = sf_tree
        # Detach before deleting the appended scene (Blender ID-user bug).
        sf.compositing_node_group = None
        if old_tree is not None and old_tree != sf_tree and old_tree.users == 0:
            bpy.data.node_groups.remove(old_tree)
        return
    ensure_comp_node_tree(st)
    sf_tree = get_comp_node_tree(sf)
    st_tree = get_comp_node_tree(st)
    if not sf_tree or not st_tree:
        return

    # Blender 4.x embeds a read-only compositor tree in its scene.
    st_tree.nodes.clear()
    node_map: dict[str, bpy.types.Node] = {}
    for node in sf_tree.nodes:
        try:
            new_node = st_tree.nodes.new(type=node.bl_idname)
        except Exception:
            continue
        if new_node.type == "GROUP":
            try:
                new_node.node_tree = node.node_tree
            except Exception:
                pass
        _copy_node_properties(node, new_node)
        node_map[node.name] = new_node

    for link in sf_tree.links:
        fnode = node_map.get(link.from_node.name)
        tnode = node_map.get(link.to_node.name)
        if not fnode or not tnode:
            continue
        try:
            fsocket = _socket_by_identifier(fnode.outputs, link.from_socket.identifier)
            tsocket = _socket_by_identifier(tnode.inputs, link.to_socket.identifier)
            if fsocket and tsocket:
                st_tree.links.new(tsocket, fsocket)
        except Exception:
            pass
    _copy_node_tree_drivers(sf_tree, st_tree)


def _prepare_controls(scene, loaded_scenes, node_trees):
    from .native_bindings import (
        extract_root_input_bindings, materialize_root_input_bindings,
        remove_invalid_drivers, store_driver_bindings, upgrade_native_bindings,
    )

    tree = get_comp_node_tree(scene)
    # Assets store neutral controls with their effect nodes muted. Keep them
    # live, as upstream does: socket edits do not reliably publish msgbus events.
    for group in tree.nodes:
        if group.type != "GROUP" or group.node_tree is None:
            continue
        for node in group.node_tree.nodes:
            match = re.match(r"inputs\[(\d+)\]", node.name)
            if match and int(match.group(1)) < len(group.inputs):
                node.mute = False
                if int(match.group(1)) == 22 and node.type == "GROUP":
                    _repair_denoise_neutral_input(node.node_tree)
    if bpy.app.version >= (5, 0):
        bindings = extract_root_input_bindings(node_trees, tree)
        remaining = materialize_root_input_bindings(tree, bindings)
        store_driver_bindings(tree, remaining)
        upgrade_native_bindings(tree)
        if remaining:
            raise ValueError(f"Unsupported Colorista control bindings: {len(remaining)}")

    # Use the explicit work scene, never whichever window happens to be active.
    for node_tree in node_trees:
        animation = node_tree.animation_data
        if animation is None:
            continue
        for curve in animation.drivers:
            for variable in curve.driver.variables:
                if variable.type == "CONTEXT_PROP":
                    variable.type = "SINGLE_PROP"
                    for target in variable.targets:
                        target.id_type = "SCENE"
                        target.id = scene
                for target in variable.targets:
                    if target.id_type == "SCENE" and target.id in loaded_scenes:
                        target.id = scene
                    path = target.data_path
                    if bpy.app.version >= (5, 0) and path.startswith("node_tree."):
                        path = "compositing_node_group." + path[len("node_tree."):]
                    target.data_path = path
    removed = remove_invalid_drivers(node_trees, scene)
    if removed:
        logger.warning("Removed %d invalid legacy Colorista drivers", removed)
    tree.update_tag()


def _repair_denoise_neutral_input(tree):
    """Keep preceding clarity effects when Reduce Noise is zero.

    The upstream asset blends from its unprocessed guide image at zero. That
    cancels Texture, Clarity and both Sharpen controls now that nodes stay live.
    Only replace the guide-to-Mix base link; retain the bilateral guide itself.
    """
    for node in tree.nodes:
        if node.bl_idname not in {"ShaderNodeMix", "CompositorNodeMixRGB"}:
            continue
        base = node.inputs[6] if node.bl_idname == "ShaderNodeMix" else node.inputs[1]
        for link in list(base.links):
            if link.from_node.type != "GROUP_INPUT" or link.from_socket.name != "依据":
                continue
            source = link.from_node.outputs.get("Image")
            if source is not None:
                tree.links.remove(link)
                tree.links.new(source, base)


def _resource_default_blend_path() -> Path:
    # Choose preset by Blender UI language.
    try:
        lang = getattr(getattr(bpy.context, "preferences", None), "view", None)
        lang = getattr(lang, "language", "") or ""
    except Exception:
        lang = ""

    resource_root = Path(__file__).parent / "resource"
    return resolve_default_blend_path(resource_root, lang)


def _try_load_default_blend_into_scene(scene: bpy.types.Scene) -> bool:
    """Try to load Colorista default preset into the target scene.

    If the blend file does not exist or fails to load, returns False.
    """
    blend_path = _resource_default_blend_path()
    if not blend_path.exists():
        return False

    old_groups = set(bpy.data.node_groups)
    old_scenes = set(bpy.data.scenes)
    load_sce_name = "AC-Coloring"
    try:
        with bpy.data.libraries.load(blend_path.as_posix(), link=False) as (df, dt):
            if load_sce_name not in df.scenes:
                load_sce_name = df.scenes[0] if df.scenes else ""
            if not load_sce_name:
                return False
            dt.scenes.append(load_sce_name)
    except Exception:
        logger.exception("Unable to load Colorista preset %s", blend_path)
        return False

    new_scenes = list(set(bpy.data.scenes) - old_scenes)
    if not new_scenes:
        return False

    # pick the loaded scene (prefer AC-Coloring)
    from_scene = None
    for s in new_scenes:
        if s.name == "AC-Coloring":
            from_scene = s
            break
    from_scene = from_scene or new_scenes[0]

    try:
        _copy_comp_node_tree(from_scene, scene)
        node_trees = (set(bpy.data.node_groups) - old_groups) | {get_comp_node_tree(scene)}
        _prepare_controls(scene, set(new_scenes), node_trees)
        return True
    except Exception:
        logger.exception("Unable to prepare Colorista controls from %s", blend_path)
        return False
    finally:
        # cleanup loaded scenes (and unused node groups if possible)
        for s in new_scenes:
            try:
                if bpy.app.version >= (5, 0):
                    s.compositing_node_group = None
                bpy.data.scenes.remove(s)
            except Exception:
                pass


def ensure_colorista_compositor(scene: bpy.types.Scene) -> bool:
    """Load Colorista compositor preset into the target scene.

    Always import the preset, then migrate its control bindings for the host.
    Returns True if loaded, False otherwise.
    """
    return _try_load_default_blend_into_scene(scene)


def register():
    pass


def unregister():
    pass
