"""The actions a demo plays, on Blender's main thread: where each one points and what it does.

``target`` reads where the Agent's pointer goes before a step runs (an object, the faces it acts
on, the 3D cursor or a Properties tab); ``run`` makes the change through ``BAS_OT_demo_step``,
so each step is one undo step and the newest registered operator; ``revert`` undoes a demo's
steps while they are still the newest; ``try_check`` says what shows the user did a step
themselves. Names travel between steps, never object references, because undo replaces the
data. Several heroes share one scene, so a step without an object works on its hero's
``focus`` (the object it made or worked on last) rather than on whatever is active now.
Nothing here draws.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
import json
import math

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.kdtree import KDTree

from ..agent.visibility.demo import DemoStep, StepResult
from ..agent.visibility.presence import GuideCheck
from ...i18n.translations.agent_guide import CONTEXT as GUIDE_TCTX
from ...logger import logger

OPERATOR = "BAS_OT_demo_step"
Point3 = tuple[float, float, float]
_SIDES = {"top": (0, 0, 1), "bottom": (0, 0, -1), "front": (0, -1, 0), "back": (0, 1, 0), "left": (-1, 0, 0),
          "right": (1, 0, 0)}
_AXES = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}
# A face looks to a side when its normal is within about 35 degrees of it.
_SIDE_DOT = .82
_ERRORS = (AttributeError, KeyError, ReferenceError, RuntimeError, TypeError, ValueError)
# The RNA property types that can hold an array (``is_array`` exists on these only).
_NUMBER_TYPES = frozenset({"BOOLEAN", "INT", "FLOAT"})


class DemoActionError(RuntimeError):
    """A step cannot run here; the message says why, for the model and the caption."""


@dataclass(frozen=True)
class DemoTarget:
    """Where a step points, in world space; ``end`` makes it a drag. ``tab`` and ``label`` point into
    the Properties editor instead, and a target with neither points at the viewport's middle."""

    point: Point3 | None = None
    end: Point3 | None = None
    tab: str = ""
    label: str = ""
    # What a rotation turns around: a drag from ``point`` to ``end`` follows an arc about it.
    pivot: Point3 | None = None


def _tuple(vector: Vector) -> Point3:
    return float(vector.x), float(vector.y), float(vector.z)


def _object(step: DemoStep, *, mesh: bool = False) -> bpy.types.Object:
    name = str(step.params.get("object", ""))
    obj = bpy.data.objects.get(name) if name else bpy.context.view_layer.objects.active
    if obj is None:
        raise DemoActionError(f"no object named “{name}”" if name else "no object is active")
    if mesh and obj.type != "MESH":
        raise DemoActionError(f"“{obj.name}” is not a mesh")
    return obj


def _center(obj: bpy.types.Object) -> Vector:
    corners = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    return sum(corners, Vector()) / len(corners)


def _radius(obj: bpy.types.Object) -> float:
    return max(.1, max(obj.dimensions) * .5)


def _faces(obj: bpy.types.Object, side: str) -> tuple[Vector, list[int]]:
    """The world center of the faces looking to ``side`` and their indexes (all faces for "all").

    Edit mode reads the edit mesh itself; nothing is written back, so this is safe while drawing.
    """
    normal_matrix = obj.matrix_world.to_3x3().inverted_safe().transposed()
    direction = Vector(_SIDES.get(side, (0, 0, 1)))
    if obj.mode == "EDIT":
        mesh = bmesh.from_edit_mesh(obj.data)
        mesh.faces.ensure_lookup_table()
        faces = [(face.index, face.normal, face.calc_center_median()) for face in mesh.faces]
    else:
        faces = [(polygon.index, polygon.normal, polygon.center) for polygon in obj.data.polygons]
    chosen, centers = [], []
    for index, normal, center in faces:
        world_normal = (normal_matrix @ normal).normalized()
        if side == "all" or world_normal.dot(direction) >= _SIDE_DOT:
            chosen.append(index)
            centers.append(obj.matrix_world @ center)
    if not centers:
        return _center(obj), []
    if side in _SIDES:
        # The faces furthest toward that side, so a cup's rim is not mixed with its inner floor.
        reach = max(center.dot(direction) for center in centers)
        keep = [(index, center) for index, center in zip(chosen, centers) if center.dot(direction) >= reach - 1e-4]
        chosen, centers = [index for index, _center in keep], [center for _index, center in keep]
    return sum(centers, Vector()) / len(centers), chosen


def _selection(obj: bpy.types.Object) -> tuple[Vector, Vector, list[Vector]]:
    """The selection's world center, average normal and boundary points (edit mode), or the object's."""
    if obj.mode != "EDIT" or obj.type != "MESH":
        center = _center(obj)
        return center, Vector((0, 0, 1)), [center + Vector((_radius(obj), 0, 0))]
    mesh = bmesh.from_edit_mesh(obj.data)
    world = obj.matrix_world
    normal_matrix = world.to_3x3().inverted_safe().transposed()
    verts = [vert for vert in mesh.verts if vert.select]
    faces = [face for face in mesh.faces if face.select]
    if not verts:
        center = _center(obj)
        return center, Vector((0, 0, 1)), [center]
    center = sum((world @ vert.co for vert in verts), Vector()) / len(verts)
    normal = sum(((normal_matrix @ face.normal) for face in faces), Vector())
    normal = normal.normalized() if normal.length > 1e-9 else Vector((0, 0, 1))
    boundary = [world @ vert.co for vert in verts
                if any(not face.select for face in vert.link_faces)] or [world @ vert.co for vert in verts]
    return center, normal, boundary


def _properties_tab(path: str) -> str:
    if path.startswith("scene.render") or path.startswith("scene.cycles") or path.startswith("scene.eevee"):
        return "RENDER"
    root = path.split(".", 1)[0].split("[", 1)[0]
    return {"world": "WORLD", "object": "OBJECT", "material": "MATERIAL", "view_layer": "VIEW_LAYER"}.get(root, "SCENE")


# Steps that act on an object; one without an object works on its hero's focus.
_ON_OBJECT = frozenset({"mode", "select_faces", "move", "rotate", "scale", "extrude", "inset", "bevel", "loop_cut",
                        "modifier", "smooth", "material", "property"})


def focused(step: DemoStep, focus: str) -> DemoStep:
    """``step`` aimed at the hero's ``focus`` object when it names none and that object still exists."""
    if not focus or step.action not in _ON_OBJECT or step.params.get("object") or bpy.data.objects.get(focus) is None:
        return step
    if step.action == "property" and step.params.get("path", "").split(".", 1)[0] not in {"object", "material"}:
        return step
    return replace(step, params={**step.params, "object": focus})


def step_objects(step: DemoStep, focus: str = "") -> tuple[str, ...]:
    """The objects the step will change, as the scene is now; none for a step that only adds one, turns the
    view or sets a scene property."""
    step = focused(step, focus)
    if step.action in {"add", "view", "property"}:
        return ()
    name = step.params.get("object")
    if name:
        return (name,) if name in bpy.data.objects else ()
    active = bpy.context.view_layer.objects.active
    return (active.name,) if active is not None else ()


def in_edit_mode() -> bool:
    """Whether the scene is in edit mode now (the hero who entered it keeps it)."""
    try:
        return bpy.context.mode.startswith("EDIT")
    except (AttributeError, RuntimeError):
        return False


def _location(value: dict | list | str | float | bool | None) -> Point3 | None:
    """The first "location" (three numbers) anywhere in a scene tool's arguments."""
    if isinstance(value, dict):
        found = value.get("location")
        if isinstance(found, list) and len(found) == 3 and all(isinstance(item, (int, float)) for item in found):
            return float(found[0]), float(found[1]), float(found[2])
        value = list(value.values())
    if isinstance(value, list):
        for item in value:
            found = _location(item)
            if found is not None:
                return found
    return None


def _tool_target(params: dict) -> DemoTarget:
    """Where a staged scene tool's change happens: the first object it names, else a location it gives, else
    the active object."""
    for name in params.get("objects", ()):
        obj = bpy.data.objects.get(name) if isinstance(name, str) else None
        if obj is not None:
            return DemoTarget(point=_tuple(_center(obj)))
    try:
        found = _location(json.loads(params.get("arguments") or "{}"))
    except ValueError:
        found = None
    if found is not None:
        return DemoTarget(point=found)
    active = bpy.context.view_layer.objects.active
    return DemoTarget(point=_tuple(_center(active))) if active is not None else DemoTarget()


def target(step: DemoStep, focus: str = "") -> DemoTarget:
    """Where the step's pointer goes, read from the scene as it is before the step runs."""
    step = focused(step, focus)
    action, params = step.action, step.params
    try:
        if action == "tool":
            return _tool_target(params)
        if action == "add":
            location = params.get("location") or _tuple(bpy.context.scene.cursor.location)
            return DemoTarget(point=tuple(location))
        if action == "view":
            return DemoTarget()
        if action == "modifier":
            return DemoTarget(tab="MODIFIER", label=step.path[-1])
        if action == "material":
            return DemoTarget(tab="MATERIAL")
        if action == "property":
            return DemoTarget(tab=params.get("tab") or _properties_tab(params["path"]), label=params.get("label", ""))
        obj = _object(step)
        if action == "select_faces":
            center, _faces_found = _faces(obj, params["side"]) if obj.type == "MESH" else (_center(obj), [])
            return DemoTarget(point=_tuple(center))
        if action in {"select", "mode", "smooth", "loop_cut"}:
            return DemoTarget(point=_tuple(_center(obj)))
        center, normal, boundary = _selection(obj)
        if action == "move":
            return DemoTarget(point=_tuple(center), end=_tuple(center + Vector(params["offset"])))
        if action == "extrude":
            return DemoTarget(point=_tuple(center), end=_tuple(center + normal * params["distance"]))
        if action in {"inset", "bevel"}:
            edge = max(boundary, key=lambda point: (point - center).length)
            toward = (center - edge)
            amount = params["thickness"] if action == "inset" else params["width"]
            end = edge + (toward.normalized() * amount if toward.length > 1e-9 else Vector())
            return DemoTarget(point=_tuple(edge), end=_tuple(end))
        radius = _radius(obj)
        if action == "rotate":
            axis = Vector(_AXES[params["axis"]])
            side = Vector((1, 0, 0)) if abs(axis.x) < .9 else Vector((0, 1, 0))
            arm = (side - axis * side.dot(axis)).normalized() * radius
            turned = Matrix.Rotation(math.radians(params["degrees"]), 3, axis) @ arm
            return DemoTarget(point=_tuple(center + arm), end=_tuple(center + turned), pivot=_tuple(center))
        factor = params["factor"]
        scale = factor if isinstance(factor, float) else max(factor, key=abs)
        arm = Vector((radius, 0, 0))
        return DemoTarget(point=_tuple(center + arm), end=_tuple(center + arm * scale))
    except DemoActionError:
        return DemoTarget()
    except _ERRORS:
        logger.exception("A demo step's target could not be read")
        return DemoTarget()


# ------------------------------------------------------------------ actions

def _ensure_mode(obj: bpy.types.Object, mode: str) -> None:
    view_layer = bpy.context.view_layer
    if view_layer.objects.active != obj:
        if bpy.context.mode != "OBJECT":
            bpy.ops.object.mode_set(mode="OBJECT")
        for other in bpy.context.selected_objects:
            other.select_set(False)
        obj.select_set(True)
        view_layer.objects.active = obj
    if obj.mode != mode:
        bpy.ops.object.mode_set(mode=mode)


def _add(step: DemoStep) -> StepResult:
    params = step.params
    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    primitive = params["primitive"]
    options: dict = {}
    if "location" in params:
        options["location"] = params["location"]
    size = params.get("size")
    if primitive in {"cube", "plane", "grid", "monkey"}:
        if size is not None:
            options["size"] = size
    elif primitive == "torus":
        if size is not None:
            options["major_radius"] = size
            options["minor_radius"] = max(1e-3, size * .25)
        if "vertices" in params:
            options["major_segments"] = params["vertices"]
    else:
        if size is not None:
            options["radius"] = size
        if primitive in {"cylinder", "cone", "circle"} and "vertices" in params:
            options["vertices"] = params["vertices"]
        if primitive == "uv_sphere" and "vertices" in params:
            options["segments"] = params["vertices"]
        if primitive in {"cylinder", "cone"} and params.get("depth") is not None:
            options["depth"] = params["depth"]
    operator = getattr(bpy.ops.mesh, "primitive_" + primitive + "_add")
    if "FINISHED" not in operator(**options):
        raise DemoActionError(f"Blender did not add the {primitive}")
    obj = bpy.context.view_layer.objects.active
    if params.get("name"):
        obj.name = params["name"]
        obj.data.name = params["name"]
    return StepResult(True, obj.name, (obj.name,))


def _select(step: DemoStep) -> StepResult:
    obj = _object(step)
    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    for other in bpy.context.selected_objects:
        other.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    return StepResult(True, obj.name, (obj.name,))


def _mode(step: DemoStep) -> StepResult:
    params = step.params
    obj = _object(step, mesh=params.get("mode") == "EDIT" or "select_mode" in params)
    _ensure_mode(obj, params.get("mode") or ("EDIT" if "select_mode" in params else obj.mode))
    if "select_mode" in params:
        bpy.ops.mesh.select_mode(type=params["select_mode"])
    return StepResult(True, f"{obj.name} in {obj.mode.lower()} mode", (obj.name,))


def _select_faces(step: DemoStep) -> StepResult:
    obj = _object(step, mesh=True)
    side = step.params["side"]
    _ensure_mode(obj, "EDIT")
    bpy.ops.mesh.select_mode(type="FACE")
    bpy.ops.mesh.select_all(action="DESELECT")
    if side == "none":
        return StepResult(True, "nothing selected", (obj.name,))
    _center_found, indexes = _faces(obj, side)
    if not indexes:
        raise DemoActionError(f"“{obj.name}” has no faces looking {side}")
    mesh = bmesh.from_edit_mesh(obj.data)
    mesh.faces.ensure_lookup_table()
    for index in indexes:
        mesh.faces[index].select_set(True)
    mesh.select_flush_mode()
    bmesh.update_edit_mesh(obj.data)
    return StepResult(True, f"{len(indexes)} face{'s' if len(indexes) != 1 else ''} of {obj.name}", (obj.name,))


def _transform(step: DemoStep) -> StepResult:
    params = step.params
    obj = _object(step)
    if obj.mode != "EDIT":
        _ensure_mode(obj, "OBJECT")
    if step.action == "move":
        bpy.ops.transform.translate(value=params["offset"], orient_type="GLOBAL")
    elif step.action == "rotate":
        bpy.ops.transform.rotate(value=math.radians(params["degrees"]), orient_axis=params["axis"],
                                 orient_type="GLOBAL")
    else:
        factor = params["factor"]
        bpy.ops.transform.resize(value=(factor,) * 3 if isinstance(factor, float) else factor, orient_type="GLOBAL")
    return StepResult(True, obj.name, (obj.name,))


def _edit(step: DemoStep) -> StepResult:
    params = step.params
    obj = _object(step, mesh=True)
    _ensure_mode(obj, "EDIT")
    mesh = bmesh.from_edit_mesh(obj.data)
    if step.action != "bevel" and not any(face.select for face in mesh.faces):
        raise DemoActionError("select faces first (select_faces)")
    if step.action == "bevel" and not any(edge.select for edge in mesh.edges):
        raise DemoActionError("select edges or faces first")
    faces = len(mesh.faces)
    if step.action == "extrude":
        bpy.ops.mesh.extrude_region_shrink_fatten(TRANSFORM_OT_shrink_fatten={"value": params["distance"]})
    elif step.action == "inset":
        bpy.ops.mesh.inset(thickness=params["thickness"], depth=params.get("depth", 0.0))
    else:
        bpy.ops.mesh.bevel(offset=params["width"], segments=params.get("segments", 1), affect="EDGES")
    mesh = bmesh.from_edit_mesh(obj.data)
    return StepResult(True, f"{obj.name}: {len(mesh.faces) - faces:+d} faces", (obj.name,), faces=len(mesh.faces))


def _loop_cut(step: DemoStep) -> StepResult:
    params = step.params
    obj = _object(step, mesh=True)
    _ensure_mode(obj, "EDIT")
    mesh = bmesh.from_edit_mesh(obj.data)
    mesh.edges.ensure_lookup_table()
    axis = Vector(_AXES[params["axis"]])
    world = obj.matrix_world.to_3x3()
    best, alignment = None, 0.0
    for edge in mesh.edges:
        direction = world @ (edge.verts[1].co - edge.verts[0].co)
        if direction.length < 1e-9:
            continue
        aligned = abs(direction.normalized().dot(axis))
        if aligned > alignment + 1e-6:
            best, alignment = edge.index, aligned
    if best is None or alignment < .7:
        raise DemoActionError(f"“{obj.name}” has no edges along {params['axis']} to cut across")
    bpy.ops.mesh.loopcut_slide(MESH_OT_loopcut={"number_cuts": params["cuts"], "edge_index": best,
                                                "object_index": 0},
                               TRANSFORM_OT_edge_slide={"value": 0.0})
    mesh = bmesh.from_edit_mesh(obj.data)
    return StepResult(True, f"{params['cuts']} loop{'s' if params['cuts'] > 1 else ''} on {obj.name}", (obj.name,),
                      faces=len(mesh.faces))


def _modifier(step: DemoStep) -> StepResult:
    params = step.params
    obj = _object(step)
    modifier = obj.modifiers.new(name=step.path[-1], type=params["type"])
    if modifier is None:
        raise DemoActionError(f"“{obj.name}” cannot take a {params['type']} modifier")
    for key, value in params.get("settings", {}).items():
        definition = modifier.bl_rna.properties.get(key)
        if definition is None:
            continue
        if definition.subtype == "ANGLE" and isinstance(value, float):
            value = math.radians(value)
        # Only boolean, integer and float properties can be arrays (and only they have ``is_array``):
        # an enum such as a bevel's limit method has neither.
        array = definition.type in _NUMBER_TYPES and definition.is_array and isinstance(value, list)
        if array and definition.type == "BOOLEAN":
            value = tuple(bool(item) for item in value[:definition.array_length]) + tuple(
                getattr(modifier, key))[len(value):]
        elif array:
            current = tuple(getattr(modifier, key))
            value = tuple(float(item) for item in value[:len(current)]) + current[len(value):]
        setattr(modifier, key, value)
    return StepResult(True, f"{modifier.name} on {obj.name}", (obj.name,))


def _smooth(step: DemoStep) -> StepResult:
    obj = _object(step, mesh=True)
    _ensure_mode(obj, "OBJECT")
    angle = math.radians(step.params.get("angle", 30.0))
    if hasattr(bpy.ops.object, "shade_auto_smooth"):
        bpy.ops.object.shade_auto_smooth(angle=angle)
    elif hasattr(bpy.ops.object, "shade_smooth_by_angle"):
        bpy.ops.object.shade_smooth_by_angle(angle=angle)
    else:
        bpy.ops.object.shade_smooth()
    return StepResult(True, obj.name, (obj.name,))


def _new_material(step: DemoStep) -> tuple[bpy.types.Object, bpy.types.Material]:
    """The material step's New: a fresh material in the object's first slot."""
    obj = _object(step)
    if not hasattr(obj.data, "materials"):
        raise DemoActionError(f"“{obj.name}” cannot hold a material")
    material = bpy.data.materials.new(step.params.get("name") or "Material")
    material.use_nodes = True
    if obj.data.materials:
        obj.data.materials[0] = material
    else:
        obj.data.materials.append(material)
    obj.active_material_index = 0
    return obj, material


def prepare(step: DemoStep, focus: str = "") -> str:
    """What a step shows before its last click, done when that click lands: a material step's New makes the
    material, so the Properties editor shows it before the Base Color click.

    Nothing here pushes an undo step: the step's action at its last click pushes one that holds both. It
    returns the material's name ("" for a step with nothing to prepare, or when it could not)."""
    step = focused(step, focus)
    if step.action != "material":
        return ""
    try:
        obj, material = _new_material(step)
    except DemoActionError:
        return ""
    except _ERRORS:
        logger.exception("A demo step could not prepare")
        return ""
    _PREPARED[obj.name] = material.name
    return material.name


def _material(step: DemoStep) -> StepResult:
    params = step.params
    obj = _object(step)
    prepared = _PREPARED.pop(obj.name, "")
    material = obj.active_material if prepared and obj.active_material and obj.active_material.name == prepared else None
    if material is None:
        obj, material = _new_material(step)
    color = (*params["color"], 1.0)
    material.diffuse_color = color
    shader = next((node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED"), None)
    if shader is not None:
        shader.inputs["Base Color"].default_value = color
        for key, socket in (("metallic", "Metallic"), ("roughness", "Roughness")):
            if key in params:
                shader.inputs[socket].default_value = params[key]
    return StepResult(True, f"{material.name} on {obj.name}", (obj.name,))


def _property(step: DemoStep) -> StepResult:
    path, value = step.params["path"], step.params["value"]
    root_name, _dot, rest = path.partition(".")
    context = bpy.context
    named = bpy.data.objects.get(str(step.params.get("object", ""))) if step.params.get("object") else None
    roots = {"scene": context.scene, "view_layer": context.view_layer, "world": context.scene.world,
             "object": named or context.view_layer.objects.active}
    active = roots["object"]
    roots["material"] = active.active_material if active is not None else None
    root = roots.get(root_name.split("[", 1)[0])
    if root is None or not rest:
        raise DemoActionError(f"nothing to set at {path}")
    owner_path, _dot, name = rest.rpartition(".")
    owner = root.path_resolve(owner_path) if owner_path else root
    definition = owner.bl_rna.properties.get(name)
    if definition is None or definition.is_readonly:
        raise DemoActionError(f"{path} cannot be set")
    if definition.type == "BOOLEAN":
        value = value if isinstance(value, bool) else str(value).strip().lower() in {"true", "1", "yes", "on"}
    elif definition.type == "INT":
        value = int(float(value))
    elif definition.type == "FLOAT" and not definition.is_array:
        value = float(value)
    elif definition.type == "ENUM":
        value = str(value).upper()
    setattr(owner, name, value)
    return StepResult(True, f"{path} = {getattr(owner, name)!r}"[:120])


def _view(step: DemoStep) -> StepResult:
    view = step.params["view"]
    if view in {"FRONT", "BACK", "RIGHT", "LEFT", "TOP", "BOTTOM"}:
        bpy.ops.view3d.view_axis(type=view)
    elif view == "CAMERA":
        if bpy.context.scene.camera is None:
            raise DemoActionError("the scene has no camera")
        bpy.ops.view3d.view_camera()
    elif view == "SELECTED":
        bpy.ops.view3d.view_selected()
    else:
        bpy.ops.view3d.view_all()
    return StepResult(True, view.lower())


_RUNS: dict[str, Callable[[DemoStep], StepResult]] = {
    "add": _add, "select": _select, "mode": _mode, "select_faces": _select_faces, "move": _transform,
    "rotate": _transform, "scale": _transform, "extrude": _edit, "inset": _edit, "bevel": _edit,
    "loop_cut": _loop_cut, "modifier": _modifier, "smooth": _smooth, "material": _material,
    "property": _property, "view": _view,
}
# The step the operator runs next and what it made; one at a time, on the main thread.
_PENDING: list[DemoStep] = []
_DONE: list[StepResult] = []
# Materials a step's New made (object name -> material name); its Base Color click finishes them.
_PREPARED: dict[str, str] = {}


# ------------------------------------------------------------------ drags that follow the hand

# Steps whose change follows the hand while it drags.
PROGRESSIVE = frozenset({"move", "rotate", "scale", "extrude", "inset", "bevel"})


@dataclass(frozen=True)
class _Drag:
    """A drag's change while the hand drags, so the scene follows it.

    A transform keeps where its object (``base``) or its selected vertices (``verts``, world space) were
    and turns about ``pivot``. Extrude, inset and bevel made their geometry when the drag began: each
    vertex goes from ``origin`` (where it grows from) to ``final``, and ``result`` is what they made.
    """

    obj: str
    kind: str
    action: str
    params: dict
    base: Matrix | None = None
    verts: tuple[tuple[int, Vector], ...] = ()
    pivot: Vector | None = None
    origin: tuple[Vector, ...] = ()
    final: tuple[Vector, ...] = ()
    result: StepResult | None = None


# Drags in progress by the player's run (demo id, run).
_DRAGS: dict[tuple[int, int], _Drag] = {}
# The drag the operator finishes with the step it runs next.
_FINISHING: list[_Drag] = []


def _place(obj: bpy.types.Object, coords: tuple[Vector, ...]) -> None:
    mesh = bmesh.from_edit_mesh(obj.data)
    mesh.verts.ensure_lookup_table()
    for vert, co in zip(mesh.verts, coords):
        vert.co = co
    bmesh.update_edit_mesh(obj.data, loop_triangles=True, destructive=False)


def _partial(drag: _Drag, progress: float) -> Matrix:
    """The world-space change of a transform ``progress`` (0 to 1) of the way."""
    params = drag.params
    if drag.action == "move":
        return Matrix.Translation(Vector(params["offset"]) * progress)
    pivot = drag.pivot if drag.pivot is not None else Vector()
    if drag.action == "rotate":
        turn = Matrix.Rotation(math.radians(params["degrees"]) * progress, 4, Vector(_AXES[params["axis"]]))
    else:
        factor = params["factor"]
        factors = (factor,) * 3 if isinstance(factor, float) else tuple(factor)
        turn = Matrix.Diagonal((*(1. + (value - 1.) * progress for value in factors), 1.))
    return Matrix.Translation(pivot) @ turn @ Matrix.Translation(-pivot)


def _begin(step: DemoStep) -> _Drag | None:
    obj = _object(step)
    params = step.params
    if step.action in {"move", "rotate", "scale"}:
        if obj.mode != "EDIT":
            return _Drag(obj.name, "object", step.action, dict(params), base=obj.matrix_world.copy(),
                         pivot=obj.matrix_world.translation.copy())
        if obj.type != "MESH":
            return None
        world = obj.matrix_world
        verts = tuple((vert.index, world @ vert.co) for vert in bmesh.from_edit_mesh(obj.data).verts if vert.select)
        if not verts:
            return None
        pivot = sum((co for _index, co in verts), Vector()) / len(verts)
        return _Drag(obj.name, "verts", step.action, dict(params), verts=verts, pivot=pivot)
    if obj.type != "MESH" or obj.mode != "EDIT":
        return None
    mesh = bmesh.from_edit_mesh(obj.data)
    if not (any(edge.select for edge in mesh.edges) if step.action == "bevel" else any(face.select for face in mesh.faces)):
        return None
    faces = len(mesh.faces)
    if step.action == "extrude":
        # The new geometry first sits on what it grows from; the push along the normals is the drag.
        bpy.ops.mesh.extrude_region_shrink_fatten(TRANSFORM_OT_shrink_fatten={"value": 0.})
        origin = tuple(vert.co.copy() for vert in bmesh.from_edit_mesh(obj.data).verts)
        bpy.ops.transform.shrink_fatten(value=params["distance"])
    else:
        before = [vert.co.copy() for vert in mesh.verts]
        tree = KDTree(len(before))
        for index, co in enumerate(before):
            tree.insert(co, index)
        tree.balance()
        if step.action == "inset":
            bpy.ops.mesh.inset(thickness=params["thickness"], depth=params.get("depth", 0.))
        else:
            bpy.ops.mesh.bevel(offset=params["width"], segments=params.get("segments", 1), affect="EDGES")
        # Each vertex grows from the nearest one there was before.
        origin = tuple(tree.find(vert.co)[0].copy() for vert in bmesh.from_edit_mesh(obj.data).verts)
    mesh = bmesh.from_edit_mesh(obj.data)
    final = tuple(vert.co.copy() for vert in mesh.verts)
    result = StepResult(True, f"{obj.name}: {len(mesh.faces) - faces:+d} faces", (obj.name,), faces=len(mesh.faces))
    _place(obj, origin)
    return _Drag(obj.name, "morph", step.action, dict(params), origin=origin, final=final, result=result)


def begin_drag(step: DemoStep, override: dict, focus: str, key: tuple[int, int]) -> bool:
    """A drag starts (its step has the stage): read what it changes so the change follows the hand
    (``drag_to``) until the step's action finishes it. Extrude, inset and bevel make their geometry now,
    collapsed onto where it grows from. Nothing here pushes an undo step."""
    step = focused(step, focus)
    if step.action not in PROGRESSIVE or key in _DRAGS:
        return False
    try:
        with bpy.context.temp_override(**override):
            drag = _begin(step)
    except DemoActionError:
        return False
    except _ERRORS:
        logger.exception("A demo drag could not begin")
        return False
    if drag is None:
        return False
    _DRAGS[key] = drag
    return True


def drag_to(key: tuple[int, int], progress: float) -> None:
    """The scene as far as the hand dragged (``progress`` 0 to 1)."""
    drag = _DRAGS.get(key)
    obj = bpy.data.objects.get(drag.obj) if drag is not None else None
    if drag is None or obj is None:
        return
    progress = max(0., min(1., progress))
    try:
        if drag.kind == "morph":
            if obj.mode == "EDIT":
                _place(obj, tuple(start.lerp(end, progress) for start, end in zip(drag.origin, drag.final)))
        elif drag.kind == "object":
            obj.matrix_world = _partial(drag, progress) @ drag.base
        elif obj.mode == "EDIT":
            change, inverse = _partial(drag, progress), obj.matrix_world.inverted()
            _place_some(obj, tuple((index, inverse @ (change @ co)) for index, co in drag.verts))
    except _ERRORS:
        logger.debug("A demo drag could not follow the hand")


def _place_some(obj: bpy.types.Object, coords: tuple[tuple[int, Vector], ...]) -> None:
    mesh = bmesh.from_edit_mesh(obj.data)
    mesh.verts.ensure_lookup_table()
    for index, co in coords:
        if index < len(mesh.verts):
            mesh.verts[index].co = co
    bmesh.update_edit_mesh(obj.data, loop_triangles=True, destructive=False)


def _restore(drag: _Drag, obj: bpy.types.Object) -> None:
    """A transform's object or vertices back where the drag began."""
    if drag.kind == "object" and drag.base is not None:
        obj.matrix_world = drag.base
    elif drag.kind == "verts" and obj.mode == "EDIT":
        inverse = obj.matrix_world.inverted()
        _place_some(obj, tuple((index, inverse @ co) for index, co in drag.verts))


def _finish(drag: _Drag, step: DemoStep) -> StepResult:
    """The step's action at the drag's end: a transform starts over from where it began and runs once; the
    geometry extrude, inset and bevel made settles where it ends."""
    obj = bpy.data.objects.get(drag.obj)
    if obj is None:
        raise DemoActionError(f"“{drag.obj}” is gone")
    if drag.kind == "morph":
        if obj.mode != "EDIT" or drag.result is None:
            raise DemoActionError(f"“{obj.name}” left edit mode during the drag")
        _place(obj, drag.final)
        return drag.result
    _restore(drag, obj)
    return _RUNS[step.action](step)


def dragging(key: tuple[int, int]) -> bool:
    return key in _DRAGS


def drop_drag(key: tuple[int, int], override: dict) -> None:
    """A drag that ends without its step (stopped, replayed): the scene goes back to how the step found it.

    Extrude, inset and bevel made their geometry without an undo step: it is kept as one and taken back."""
    drag = _DRAGS.pop(key, None)
    obj = bpy.data.objects.get(drag.obj) if drag is not None else None
    if drag is None or obj is None:
        return
    try:
        with bpy.context.temp_override(**override):
            if drag.kind == "morph":
                if obj.mode == "EDIT":
                    _place(obj, drag.final)
                bpy.ops.ed.undo_push(message="Demo drag")
                bpy.ops.ed.undo()
            else:
                _restore(drag, obj)
    except _ERRORS:
        logger.exception("A demo drag could not be put back")


class BAS_OT_demo_step(bpy.types.Operator):
    """One step of an Agent demo: one undo step the user can take back with Ctrl+Z."""

    bl_idname = "bas.demo_step"
    bl_label = "Agent demo step"
    bl_translation_context = GUIDE_TCTX
    bl_options = {"REGISTER", "UNDO", "INTERNAL"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return bool(_PENDING)

    def execute(self, context: bpy.types.Context) -> set[str]:
        step = _PENDING.pop()
        drag = _FINISHING.pop() if _FINISHING else None
        try:
            result = _finish(drag, step) if drag is not None else _RUNS[step.action](step)
        except DemoActionError as error:
            _DONE.append(StepResult(False, str(error)))
            return {"CANCELLED"}
        except _ERRORS as error:
            logger.exception("A demo step failed")
            _DONE.append(StepResult(False, f"{type(error).__name__}: {error}"[:200]))
            return {"CANCELLED"}
        _DONE.append(result)
        return {"FINISHED"}


def run(step: DemoStep, override: dict, focus: str = "", key: tuple[int, int] | None = None) -> StepResult:
    """Run the step as one undo step in the viewport's context; ``undo`` names the operator that holds it.

    A step without an object works on ``focus``, the hero's own object. A drag that followed the hand
    (``key``) is finished instead of run again."""
    _PENDING[:] = [focused(step, focus)]
    _FINISHING[:] = [_DRAGS.pop(key)] if key is not None and key in _DRAGS else []
    _DONE.clear()
    try:
        with bpy.context.temp_override(**override):
            # A call from Python pushes its undo step and registers itself only when asked to.
            bpy.ops.bas.demo_step("EXEC_DEFAULT", True)
    except _ERRORS as error:
        logger.exception("A demo step could not run")
        return StepResult(False, f"{type(error).__name__}: {error}"[:200])
    finally:
        _PENDING.clear()
        _FINISHING.clear()
    result = _DONE.pop() if _DONE else StepResult(False, "the step did not run")
    if not result.ok:
        return result
    operators = bpy.context.window_manager.operators
    last = operators[-1] if operators else None
    pointer = last.as_pointer() if last is not None and last.bl_idname == OPERATOR else 0
    return replace(result, undo=pointer)


def mark_start(override: dict, message: str) -> None:
    """One undo point before a demo's first step, holding the scene exactly as the demo found it."""
    try:
        with bpy.context.temp_override(**override):
            bpy.ops.ed.undo_push(message=message)
    except _ERRORS:
        logger.exception("The demo's starting point could not be kept")


def newest(undo: tuple[int, ...]) -> bool:
    """The demo's steps are still the newest operators, in order, so undoing them reverts only the demo."""
    if not undo or not all(undo):
        return False
    operators = bpy.context.window_manager.operators
    if len(operators) < len(undo):
        return False
    return tuple(operator.as_pointer() for operator in operators[-len(undo):]) == tuple(undo)


def revert(count: int, override: dict) -> bool:
    """Undo the demo's ``count`` steps; the caller checked ``newest`` first."""
    try:
        with bpy.context.temp_override(**override):
            for _index in range(count):
                bpy.ops.ed.undo()
    except _ERRORS:
        logger.exception("A demo could not be undone")
        return False
    return True


def try_check(step: DemoStep, result: StepResult | None, before: int) -> GuideCheck | None:
    """What shows the user did the step themselves, for "Try it yourself"; ``before`` is how many
    mesh objects the scene held when the try began. Steps without a readable result have none."""
    action, params = step.action, step.params
    name = result.objects[0] if result is not None and result.objects else str(params.get("object", ""))
    if action == "add":
        return GuideCheck("count", value=str(before + 1))
    if action == "select" and name:
        return GuideCheck("active", name=name)
    if action == "mode":
        if "select_mode" in params:
            return GuideCheck("property", value="true",
                              path="scene.tool_settings.mesh_select_mode[" + str(
                                  {"VERT": 0, "EDGE": 1, "FACE": 2}[params["select_mode"]]) + "]")
        return GuideCheck("mode", value=params["mode"])
    if action == "select_faces" and params["side"] != "none":
        return GuideCheck("selection", value="FACE")
    if action in {"extrude", "inset", "bevel", "loop_cut"}:
        return GuideCheck("faces", value=str(result.faces)) if result is not None and result.faces else None
    if action == "modifier":
        return GuideCheck("modifier", value=params["type"])
    if action == "smooth":
        return GuideCheck("smooth")
    if action == "material":
        return GuideCheck("color", value="#%02x%02x%02x" % tuple(round(channel * 255) for channel in params["color"]))
    if action == "property":
        value = params["value"]
        return GuideCheck("property", value=("true" if value else "false") if isinstance(value, bool) else str(value),
                          path=params["path"])
    return None


def mesh_objects() -> int:
    return sum(1 for obj in bpy.context.scene.objects if obj.type == "MESH")


__all__ = ["BAS_OT_demo_step", "DemoActionError", "DemoTarget", "OPERATOR", "PROGRESSIVE", "begin_drag", "drag_to",
           "dragging", "drop_drag", "focused", "in_edit_mode", "mark_start", "mesh_objects", "newest", "prepare",
           "revert", "run", "step_objects", "target", "try_check"]
