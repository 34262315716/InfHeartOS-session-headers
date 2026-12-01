"""How a point cloud shades: emission (its own colours, unlit) or Principled (lit by the scene).

Every imported point cloud starts with emission, on Blender 5.2 and 5.3 alike;
Master Move's shading move switches between the two (``scene_actions``). Both
materials sit on the cloud's own data, so switching back and forth keeps any
change made to either and touches no other object. A material the user built
is never rewritten: switching adds the other one beside it.
"""
from __future__ import annotations

import bpy

EMISSION = "emission"
PRINCIPLED = "principled"
# The custom property naming which of the two a material is.
SHADING_PROP = "bas_point_shading"
# Blender's Gaussian Splat colour; Blender 5.2's PLY import gives "Col".
_COLOR_ATTRIBUTES = ("radiance", "Col")
_NAMES = {EMISSION: "Point Cloud · Emission", PRINCIPLED: "Point Cloud · Principled"}


def color_attribute(cloud: bpy.types.PointCloud) -> str:
    """The colour attribute the cloud carries ("radiance" stores as "radiance:base" and reads as "radiance")."""
    names = {attribute.name.split(":", 1)[0] for attribute in cloud.attributes}
    return next((name for name in _COLOR_ATTRIBUTES if name in names), _COLOR_ATTRIBUTES[0])


def _build(cloud: bpy.types.PointCloud, kind: str) -> bpy.types.Material:
    material = bpy.data.materials.new(_NAMES[kind])
    material[SHADING_PROP] = kind
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    color = tree.nodes.new("ShaderNodeAttribute")
    color.attribute_name = color_attribute(cloud)
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    output.location = (440, 0)
    if kind == EMISSION:
        shader = tree.nodes.new("ShaderNodeEmission")
        tree.links.new(color.outputs["Color"], shader.inputs["Color"])
        tree.links.new(shader.outputs["Emission"], output.inputs["Surface"])
    else:
        shader = tree.nodes.new("ShaderNodeBsdfPrincipled")
        # Matte and without a highlight: the points read as a surface's colour, lit by the scene.
        shader.inputs["Roughness"].default_value = 1.0
        shader.inputs["Specular IOR Level"].default_value = 0.0
        tree.links.new(color.outputs["Color"], shader.inputs["Base Color"])
        tree.links.new(shader.outputs["BSDF"], output.inputs["Surface"])
    shader.location = (220, 0)
    return material


def _kind_of(material: bpy.types.Material) -> str:
    """The shading a material gives: ours by its mark, the user's own by its shader nodes; "" when neither."""
    kind = material.get(SHADING_PROP)
    if kind in _NAMES:
        return kind
    if not material.use_nodes or material.node_tree is None:
        return ""
    names = {node.bl_idname for node in material.node_tree.nodes}
    if "ShaderNodeBsdfPrincipled" in names:
        return PRINCIPLED
    return EMISSION if "ShaderNodeEmission" in names else ""


def _existing(cloud: bpy.types.PointCloud, kind: str) -> bpy.types.Material | None:
    """A material the cloud already has for ``kind``: the user's own first, then one this module made."""
    materials = [material for material in cloud.materials if material is not None and _kind_of(material) == kind]
    own = [material for material in materials if material.get(SHADING_PROP) != kind]
    return (own or materials or [None])[0]


def has_color(cloud: bpy.types.PointCloud) -> bool:
    names = {attribute.name.split(":", 1)[0] for attribute in cloud.attributes}
    return any(name in names for name in _COLOR_ATTRIBUTES)


def current_shading(cloud: bpy.types.PointCloud) -> str:
    """Which one shows: the first slot's kind; a material of the user's own reads as Principled if it is one."""
    first = cloud.materials[0] if len(cloud.materials) else None
    # Blender 5.3 draws a Gaussian Splat without a material in its own colours, as emission does.
    return (_kind_of(first) or EMISSION) if first is not None else EMISSION


def set_shading(cloud: bpy.types.PointCloud, kind: str) -> None:
    """Show ``kind`` first on the cloud, keeping every other material it has (the user's own reused first)."""
    if kind not in _NAMES:
        raise ValueError("Unknown point cloud shading")
    material = _existing(cloud, kind)
    if material is None:
        material = _build(cloud, kind)
    current = [slot for slot in cloud.materials if slot is not None and slot is not material]
    cloud.materials.clear()
    cloud.materials.append(material)
    for other in current:
        cloud.materials.append(other)


def toggled(kind: str) -> str:
    return PRINCIPLED if kind == EMISSION else EMISSION
