"""Read a guide step's check: is the step done, and what is it waiting for.

The presenter (``agent_presence``) calls these on Blender's main thread a few
times a second while a step with a check is shown. They only read Blender data;
a property path is resolved by Blender (``path_resolve``), never evaluated, and
anything that cannot be read now (a missing object, path or editor) reads as
``None``, so the step simply waits.
"""
from __future__ import annotations

import re

import bmesh
import bpy

from ..agent.tools.guide_tools import CHECK_ROOTS
from ..agent.visibility.presence import GuideCheck
from .editor_reveal import tab_name
from ...i18n import _T
from ...i18n.translations.agent_guide import CONTEXT as GUIDE_TCTX


PropertyValue = bool | int | float | str | frozenset[str] | bpy.types.ID | None
_LAST = re.compile(r"(.*)\.([A-Za-z][A-Za-z0-9_]*)")
_TRUE = frozenset({"true", "1", "yes", "on"})
_FALSE = frozenset({"false", "0", "no", "off"})
_ERRORS = (AttributeError, KeyError, ReferenceError, RuntimeError, TypeError, ValueError)
# Checks of "Try it yourself" steps: a new mesh, selected faces, more faces, smooth shading, a color.
DEMO_CHECK_KINDS = frozenset({"count", "selection", "faces", "smooth", "color"})


def _root(name: str) -> bpy.types.bpy_struct | None:
    """A check root in the current context; ``object`` is the active object, ``material`` its material."""
    context = bpy.context
    if name == "scene":
        return context.scene
    if name == "view_layer":
        return context.view_layer
    if name == "world":
        return context.scene.world
    active = context.view_layer.objects.active
    if name == "object":
        return active
    return active.active_material if active is not None else None


def _split(path: str) -> tuple[str, str]:
    """(root, the rest of the path) or empty strings when the path names no root."""
    for root in sorted(CHECK_ROOTS, key=len, reverse=True):
        if path.startswith(root) and len(path) > len(root) and path[len(root)] in ".[":
            return root, path[len(root):].removeprefix(".")
    return "", ""


def _resolve(path: str) -> tuple[bool, PropertyValue]:
    """(found, value): Blender resolves the RNA path; a struct other than an ID data-block reads as not found."""
    root_name, rest = _split(path)
    root = _root(root_name) if root_name else None
    if root is None or not rest:
        return False, None
    value = root.path_resolve(rest)
    if isinstance(value, (bool, int, float, str, bpy.types.ID)):
        return True, value
    if isinstance(value, set):
        return True, frozenset(value)
    return False, None


def _matches(actual: PropertyValue, expected: str) -> bool | None:
    text = expected.strip()
    if isinstance(actual, bool):
        lowered = text.lower()
        return actual if lowered in _TRUE else (not actual) if lowered in _FALSE else None
    if isinstance(actual, (int, float)):
        try:
            number = float(text)
        except ValueError:
            return None
        return abs(float(actual) - number) <= max(1e-4, abs(number) * 1e-3)
    if isinstance(actual, str):
        return actual.casefold() == text.casefold()
    if isinstance(actual, frozenset):
        return ({item.casefold() for item in actual}
                == {item.strip().casefold() for item in text.split(",") if item.strip()})
    if isinstance(actual, bpy.types.ID):
        return actual.name == text
    return None


def check_done(check: GuideCheck) -> bool | None:
    """Whether the step is done now; ``None`` when the check cannot be read."""
    try:
        if check.kind == "property":
            found, value = _resolve(check.path)
            return _matches(value, check.value) if found else None
        context = bpy.context
        if check.kind in {"selected", "active"}:
            obj = bpy.data.objects.get(check.name)
            if obj is None:
                return None
            return obj.select_get() if check.kind == "selected" else context.view_layer.objects.active == obj
        active = context.view_layer.objects.active
        if check.kind == "mode":
            return active is not None and active.mode == check.value
        if check.kind == "modifier":
            obj = bpy.data.objects.get(check.name) if check.name else active
            return any(modifier.type == check.value for modifier in obj.modifiers) if obj is not None else None
        if check.kind == "tab":
            return any(area.type == "PROPERTIES" and area.spaces.active.context == check.value
                       for window in context.window_manager.windows for area in window.screen.areas)
        if check.kind == "count":
            return sum(1 for obj in context.scene.objects if obj.type == "MESH") >= int(check.value)
        if active is None or active.type != "MESH":
            return None
        if check.kind == "selection":
            return active.mode == "EDIT" and any(face.select for face in bmesh.from_edit_mesh(active.data).faces)
        if check.kind == "faces":
            count = (len(bmesh.from_edit_mesh(active.data).faces) if active.mode == "EDIT"
                     else len(active.data.polygons))
            return count >= int(check.value)
        if check.kind == "smooth":
            return (any(modifier.type == "NODES" and "Smooth" in modifier.name for modifier in active.modifiers)
                    or any(polygon.use_smooth for polygon in active.data.polygons[:256]))
        if check.kind == "color":
            material = active.active_material
            if material is None:
                return False
            expected = tuple(int(check.value[index:index + 2], 16) / 255 for index in (1, 3, 5))
            shader = (next((node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED"), None)
                      if material.use_nodes and material.node_tree is not None else None)
            actual = tuple(shader.inputs["Base Color"].default_value)[:3] if shader is not None else \
                tuple(material.diffuse_color)[:3]
            return max(abs(first - second) for first, second in zip(actual, expected)) <= .08
    except _ERRORS:
        return None
    return None


def _enum_name(owner: type[bpy.types.bpy_struct], prop: str, identifier: str) -> str:
    """An enum item's interface name in the current language, or the identifier."""
    try:
        definition = owner.bl_rna.properties[prop]
        item = definition.enum_items.get(identifier)
    except _ERRORS:
        return identifier
    if item is None:
        return identifier
    return bpy.app.translations.pgettext_iface(item.name, definition.translation_context)


def _engine_label(identifier: str) -> str:
    """The name of an add-on render engine (Cycles), which the engine enum's static items do not list."""
    pending = list(bpy.types.RenderEngine.__subclasses__())
    while pending:
        engine = pending.pop()
        pending.extend(engine.__subclasses__())
        # Base classes such as Hydra's have no identifier of their own.
        if vars(engine).get("bl_idname") == identifier:
            return bpy.app.translations.pgettext_iface(str(vars(engine).get("bl_label") or identifier))
    return ""


def _value_name(check: GuideCheck) -> str:
    """The value a property check waits for, as the interface shows it ("Cycles", "On")."""
    root_name, rest = _split(check.path)
    try:
        root = _root(root_name) if root_name else None
        last = _LAST.fullmatch("." + rest)
        if root is None or last is None:
            return check.value
        owner = root.path_resolve(last.group(1)[1:]) if last.group(1) else root
        definition = owner.bl_rna.properties.get(last.group(2))
    except _ERRORS:
        return check.value
    if definition is None:
        return check.value
    if definition.type == "BOOLEAN":
        return _T("On", GUIDE_TCTX) if check.value.strip().lower() in _TRUE else _T("Off", GUIDE_TCTX)
    if definition.type == "ENUM":
        item = definition.enum_items.get(check.value) or definition.enum_items.get(check.value.upper())
        if item is not None:
            return bpy.app.translations.pgettext_iface(item.name, definition.translation_context)
        if isinstance(owner, bpy.types.RenderSettings) and last.group(2) == "engine":
            try:
                return _engine_label(check.value.upper()) or check.value
            except _ERRORS:
                return check.value
    return check.value


def check_status(check: GuideCheck) -> str:
    """What the step waits for, in the interface language."""
    if check.kind == "property":
        return _T("Waiting for you to set it to “{value}”", GUIDE_TCTX).format(value=_value_name(check))
    if check.kind == "selected":
        return _T("Waiting for you to select “{name}”", GUIDE_TCTX).format(name=check.name)
    if check.kind == "active":
        return _T("Waiting for you to make “{name}” active", GUIDE_TCTX).format(name=check.name)
    if check.kind == "mode":
        return _T("Waiting for you to switch to {mode}", GUIDE_TCTX).format(
            mode=_enum_name(bpy.types.Object, "mode", check.value))
    if check.kind == "modifier":
        return _T("Waiting for you to add a “{name}” modifier", GUIDE_TCTX).format(
            name=_enum_name(bpy.types.Modifier, "type", check.value))
    if check.kind == "count":
        return _T("Waiting for you to add it", GUIDE_TCTX)
    if check.kind == "selection":
        return _T("Waiting for you to select the faces", GUIDE_TCTX)
    if check.kind == "faces":
        return _T("Waiting for you to do this step", GUIDE_TCTX)
    if check.kind == "smooth":
        return _T("Waiting for you to shade it smooth", GUIDE_TCTX)
    if check.kind == "color":
        return _T("Waiting for you to set the color", GUIDE_TCTX)
    return _T("Waiting for you to click the “{tab}” tab", GUIDE_TCTX).format(tab=tab_name(check.value))


__all__ = ["DEMO_CHECK_KINDS", "check_done", "check_status"]
