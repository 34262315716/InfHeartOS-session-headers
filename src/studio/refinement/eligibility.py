"""Shared, read-only refinement structure checks, without Blender imports.

Safe for bounded selection sampling: inspect metadata and collection lengths,
never hash geometry, scan all objects, assign identities, or read saved stores.
"""
from __future__ import annotations


STATIC_MODIFIERS = frozenset({
    "BEVEL", "SUBSURF", "SOLIDIFY", "DECIMATE", "TRIANGULATE", "WEIGHTED_NORMAL",
    "EDGE_SPLIT", "SMOOTH", "CORRECTIVE_SMOOTH", "LAPLACIANSMOOTH", "WELD",
})
VERSION_PROP = "infheartos_refinement_version"
ANCHOR_PROP = "infheartos_refinement_anchor"


def animated(data):
    animation = getattr(data, "animation_data", None)
    return bool(animation and (getattr(animation, "action", None) or getattr(animation, "drivers", ())
                               or getattr(animation, "nla_tracks", ())))


def retained_member(obj):
    getter = getattr(obj, "get", None)
    return bool(callable(getter) and (getter(VERSION_PROP) or getter(ANCHOR_PROP)))


def static_structure_reason(obj, scene=None):
    if (scene is not None and getattr(obj, "name", "") not in scene.objects
            or getattr(obj, "library", None) is not None or getattr(obj, "override_library", None) is not None):
        return "Refinement requires editable local objects in the source space"
    if getattr(obj, "type", "") not in {"MESH", "EMPTY"} or getattr(obj, "instance_type", "NONE") != "NONE":
        return "Model refinement currently supports static meshes only"
    users_scene = getattr(obj, "users_scene", None)
    if users_scene is not None and len(users_scene) != 1:
        return "Objects shared by multiple spaces must be copied before refinement"
    canvas = getattr(obj, "blender_ai_studio_property", None)
    if getattr(canvas, "canvas_type", "NONE") != "NONE":
        return "Choose a model instead of an image or video canvas"
    ancestor = obj
    while ancestor is not None:
        if (animated(ancestor) or getattr(ancestor, "constraints", ())
                or getattr(ancestor, "type", "") == "ARMATURE"
                or getattr(ancestor, "rigid_body", None) is not None
                or getattr(ancestor, "rigid_body_constraint", None) is not None):
            return "Animated or constrained models cannot be refined yet"
        ancestor = getattr(ancestor, "parent", None)
    if obj.type == "MESH":
        data = getattr(obj, "data", None)
        if data is None or getattr(data, "library", None) is not None or not getattr(data, "vertices", ()):
            return "The refinement model has no editable mesh geometry"
        if animated(data) or getattr(data, "shape_keys", None) is not None:
            return "Animated meshes and shape keys cannot be refined yet"
        if any(getattr(mod, "type", "") not in STATIC_MODIFIERS for mod in getattr(obj, "modifiers", ())):
            return "This model has modifiers that refinement cannot safely preserve"
    return ""
