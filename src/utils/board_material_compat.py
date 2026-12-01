"""Repair generated board surfaces on Blender 5.1 Vulkan, outside drawing.

Only the original generated material is recognized. The replacement belongs to
the board's object material slot, leaving shared meshes and materials intact.
"""
from __future__ import annotations

from dataclasses import dataclass
from threading import current_thread, main_thread

import bpy
import gpu

from ..logger import logger
from .canvas_type import (
    CANVAS_TYPE_IMAGE,
    CANVAS_TYPE_VIDEO,
    CANVAS_TYPE_WHITEBOARD,
    get_canvas_type,
)
from .material_alpha import create_board_surface_node


_BOARD_TYPES = frozenset({CANVAS_TYPE_IMAGE, CANVAS_TYPE_VIDEO, CANVAS_TYPE_WHITEBOARD})
_LEGACY_NODE_TYPES = frozenset({
    "ShaderNodeOutputMaterial", "ShaderNodeMixShader", "ShaderNodeBsdfTransparent",
    "ShaderNodeEmission", "ShaderNodeTexImage", "ShaderNodeUVMap",
})


@dataclass(frozen=True)
class _LegacySurface:
    output: bpy.types.ShaderNodeOutputMaterial
    mix: bpy.types.ShaderNodeMixShader
    transparent: bpy.types.ShaderNodeBsdfTransparent
    emission: bpy.types.ShaderNodeEmission
    image: bpy.types.ShaderNodeTexImage
    uv: bpy.types.ShaderNodeUVMap


def _affected_backend() -> bool:
    if bpy.app.version[:2] != (5, 1):
        return False
    try:
        return gpu.platform.backend_type_get() == "VULKAN"
    except RuntimeError:
        # There is no GPU backend in some background/load contexts.
        return False


def _legacy_surface(material: bpy.types.Material | None) -> _LegacySurface | None:
    if (material is None or material.library is not None or material.override_library is not None
            or not material.use_nodes or material.animation_data is not None
            or material.surface_render_method != "DITHERED"):
        return None
    tree = material.node_tree
    if (tree is None or tree.library is not None or tree.override_library is not None
            or tree.animation_data is not None or len(tree.nodes) != 6 or len(tree.links) != 6):
        return None
    if any(node.mute for node in tree.nodes):
        return None
    nodes = {node.bl_idname: node for node in tree.nodes}
    if nodes.keys() != _LEGACY_NODE_TYPES:
        return None
    surface = _LegacySurface(
        nodes["ShaderNodeOutputMaterial"], nodes["ShaderNodeMixShader"],
        nodes["ShaderNodeBsdfTransparent"], nodes["ShaderNodeEmission"],
        nodes["ShaderNodeTexImage"], nodes["ShaderNodeUVMap"],
    )
    if (not surface.output.is_active_output or surface.output.target != "ALL"
            or surface.image.image is None or surface.image.interpolation != "Closest"
            or surface.image.extension != "CLIP" or surface.image.projection != "FLAT"
            or surface.uv.from_instancer):
        return None
    if not all(abs(float(value) - 1.0) <= 1e-6
               for value in surface.transparent.inputs["Color"].default_value):
        return None
    if not abs(float(surface.emission.inputs["Strength"].default_value) - 1.0) <= 1e-6:
        return None
    expected = (
        (surface.uv.outputs["UV"], surface.image.inputs["Vector"]),
        (surface.image.outputs["Color"], surface.emission.inputs["Color"]),
        (surface.image.outputs["Alpha"], surface.mix.inputs["Fac"]),
        (surface.transparent.outputs["BSDF"], surface.mix.inputs[1]),
        (surface.emission.outputs["Emission"], surface.mix.inputs[2]),
        (surface.mix.outputs["Shader"], surface.output.inputs["Surface"]),
    )
    if any(not link.is_valid or link.is_muted for link in tree.links):
        return None
    if not all(any(link.from_socket == source and link.to_socket == destination
                   for link in tree.links) for source, destination in expected):
        return None
    return surface


def _copy_compatible_material(material: bpy.types.Material) -> bpy.types.Material:
    replacement = material.copy()
    try:
        surface = _legacy_surface(replacement)
        if surface is None:
            raise RuntimeError("Copied board material no longer matches the generated surface")
        tree = replacement.node_tree
        node = create_board_surface_node(tree)
        node.location = surface.emission.location
        tree.links.new(surface.image.outputs["Color"], node.inputs["Emission Color"])
        tree.links.new(surface.image.outputs["Alpha"], node.inputs["Alpha"])
        tree.links.new(node.outputs["BSDF"], surface.output.inputs["Surface"])
        # Keep the Image Texture node itself: ImageUser stores movie offsets,
        # frame ranges, playback flags and other existing board settings.
        for previous in (surface.mix, surface.transparent, surface.emission):
            tree.nodes.remove(previous)
        return replacement
    except Exception:
        bpy.data.materials.remove(replacement)
        raise


def _ensure_object_materials(obj: bpy.types.Object) -> int:
    if (obj.type != "MESH" or obj.library is not None or obj.override_library is not None
            or get_canvas_type(obj) not in _BOARD_TYPES):
        return 0
    changed = 0
    for slot in obj.material_slots:
        material = slot.material
        if _legacy_surface(material) is None:
            continue
        previous_link = slot.link
        replacement = None
        try:
            replacement = _copy_compatible_material(material)
            # An object override protects other objects sharing this Mesh as
            # well as ordinary models using the original generated material.
            slot.link = "OBJECT"
            slot.material = replacement
        except Exception:
            slot.link = previous_link
            if previous_link == "OBJECT":
                slot.material = material
            if replacement is not None:
                bpy.data.materials.remove(replacement)
            logger.exception("Cannot repair the generated board material on %s", obj.name)
            continue
        changed += 1
    return changed


def ensure_object_board_materials(obj: bpy.types.Object | None) -> int:
    """Repair selected legacy board slots on the main thread, never in draw."""
    if current_thread() is not main_thread():
        raise RuntimeError("Board material compatibility must run on Blender's main thread")
    if obj is None or not _affected_backend():
        return 0
    return _ensure_object_materials(obj)


def ensure_scene_board_materials(scene: bpy.types.Scene | None) -> int:
    """Repair old boards once when entering their scene or board interface."""
    if current_thread() is not main_thread():
        raise RuntimeError("Board material compatibility must run on Blender's main thread")
    if scene is None or not _affected_backend():
        return 0
    return sum(_ensure_object_materials(obj) for obj in scene.objects)
