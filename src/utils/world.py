from __future__ import annotations

from pathlib import Path

import bpy

from . import load_image

_LINEAR_IMAGE_SUFFIXES = {".hdr", ".exr", ".tif", ".tiff"}
_HDR_BLEND_PATH = Path(__file__).parents[2] / "assets" / "blend" / "hdr.blend"
_HDR_WORLD_NAME = "极景HDR标准模板"
_HDR_ENV_TEXTURE_LABEL = "hdrWorld"


def _ensure_scene_world(scene: bpy.types.Scene) -> bpy.types.World:
    world = scene.world
    if world is None:
        world = bpy.data.worlds.new("World")
        scene.world = world
    return world


def _set_image_colorspace(image: bpy.types.Image, image_path: str) -> None:
    suffix = Path(image_path).suffix.lower()
    if suffix in _LINEAR_IMAGE_SUFFIXES:
        image.colorspace_settings.name = "Linear Rec.709"


def _find_env_tex_by_label(
    node_tree: bpy.types.NodeTree,
    label: str,
) -> bpy.types.ShaderNodeTexEnvironment | None:
    for node in node_tree.nodes:
        if node.type == "TEX_ENVIRONMENT" and node.label == label:
            return node
        if node.type == "GROUP" and node.node_tree:
            found = _find_env_tex_by_label(node.node_tree, label)
            if found is not None:
                return found
    return None


def _copy_node_properties(source: bpy.types.Node, target: bpy.types.Node) -> None:
    if target.type == "GROUP":
        try:
            target.node_tree = source.node_tree
        except Exception:
            pass
    for prop_name in source.bl_rna.properties.keys():
        if target.type == "GROUP" and prop_name == "node_tree":
            continue
        try:
            setattr(target, prop_name, getattr(source, prop_name))
        except (AttributeError, TypeError):
            pass
    for inp in getattr(source, "inputs", []):
        if inp.identifier not in getattr(target, "inputs", {}):
            continue
        try:
            target.inputs[inp.identifier].default_value = inp.default_value
        except Exception:
            pass


def _copy_world_node_tree(source: bpy.types.World, target: bpy.types.World) -> None:
    source_tree = source.node_tree
    target_tree = target.node_tree
    if not source_tree or not target_tree:
        raise RuntimeError("World node tree missing")

    target_tree.nodes.clear()
    node_map: dict[str, bpy.types.Node] = {}
    for node in source_tree.nodes:
        try:
            new_node = target_tree.nodes.new(type=node.bl_idname)
        except Exception:
            continue
        _copy_node_properties(node, new_node)
        node_map[node.name] = new_node

    for link in source_tree.links:
        from_node = node_map.get(link.from_node.name)
        to_node = node_map.get(link.to_node.name)
        if not from_node or not to_node:
            continue
        from_socket = from_node.outputs.get(link.from_socket.identifier)
        to_socket = to_node.inputs.get(link.to_socket.identifier)
        if from_socket and to_socket:
            target_tree.links.new(to_socket, from_socket)


def _get_hdr_template_world() -> bpy.types.World:
    if _HDR_WORLD_NAME in bpy.data.worlds:
        return bpy.data.worlds[_HDR_WORLD_NAME]

    if not _HDR_BLEND_PATH.is_file():
        raise FileNotFoundError(f"HDR world template not found: {_HDR_BLEND_PATH}")

    old_worlds = set(bpy.data.worlds)
    with bpy.data.libraries.load(_HDR_BLEND_PATH.as_posix(), link=False) as (data_from, data_to):
        if _HDR_WORLD_NAME not in data_from.worlds:
            raise RuntimeError(f"World '{_HDR_WORLD_NAME}' not found in {_HDR_BLEND_PATH.name}")
        data_to.worlds.append(_HDR_WORLD_NAME)

    new_worlds = [w for w in bpy.data.worlds if w not in old_worlds]
    if not new_worlds:
        raise RuntimeError(f"Failed to append world '{_HDR_WORLD_NAME}'")
    return new_worlds[0]


def apply_image_as_world_hdri(image_path: str, *, strength: float = 1.0) -> bpy.types.World:
    """Apply image_path as HDRI using the packaged 极景HDR标准模板 world shader."""
    del strength  # template controls exposure; kept for API compatibility

    scene = bpy.context.scene
    world = _ensure_scene_world(scene)
    world.use_nodes = True

    template = _get_hdr_template_world()
    _copy_world_node_tree(template, world)

    image = load_image(image_path)
    _set_image_colorspace(image, image_path)

    env_tex = _find_env_tex_by_label(world.node_tree, _HDR_ENV_TEXTURE_LABEL)
    if env_tex is None:
        raise RuntimeError(f"Environment texture with label '{_HDR_ENV_TEXTURE_LABEL}' not found")

    env_tex.image = image
    return world
