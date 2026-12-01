"""结构化场景修改的 op 表: 每个 op 一条 ``OpDef`` (字段 / 规范化 / 检查 / 预演 / 应用)。

- ``normalize(raw, where)``: 工作线程, 纯 JSON 校验, 返回 params。
- ``check(scope, obj, params)``: 主线程 (预览与应用都跑), 对照活对象与目标校验,
  返回进指纹的引用信息 (目标 uid 等); 新建类 op 的 obj 为 None。
- ``hypothetical(before, params, refs)``: 由 before 状态推出预览 after。
- ``apply(scope, obj, params)``: 主线程 (operator 内) 真正修改, 返回受影响 / 新建的对象。

check / apply 收到的 params 额外带 ``object`` (请求里的对象名), 新建类 op 用它做新名字。

模块顶层不 import bpy; 需要 bpy.data 的地方经 runtime 取。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from . import runtime
from .action_types import (
    MAX_ID_NAME_CHARS,
    MAX_NAME_CHARS,
    SceneChangeError,
    assign_settings,
    boolean,
    coerce_settings,
    custom_value,
    enum,
    id_name_too_long,
    integer,
    mapping,
    number,
    text,
    uid,
    vector,
)
from .json_types import JsonObject, JsonValue

if TYPE_CHECKING:
    from bpy.types import Collection, Material, Object, Scene, ShaderNode, ViewLayer

Params = JsonObject
Normalizer = Callable[[Mapping[str, JsonValue], str], Params]
Checker = Callable[["ApplyScope", "Object | None", Params], JsonObject]
Projector = Callable[[JsonObject, Params, JsonObject], JsonObject]
Applier = Callable[["ApplyScope", "Object | None", Params], "Object | None"]

LIGHT_TYPES: tuple[str, ...] = ("POINT", "SUN", "SPOT", "AREA")
AREA_SHAPES: tuple[str, ...] = ("SQUARE", "RECTANGLE", "DISK", "ELLIPSE")
CAMERA_TYPES: tuple[str, ...] = ("PERSP", "ORTHO", "PANO")
DISPLAY_TYPES: tuple[str, ...] = ("BOUNDS", "WIRE", "SOLID", "TEXTURED")
MESH_PRIMITIVES: tuple[str, ...] = ("cube", "plane", "uv_sphere", "ico_sphere", "cylinder", "cone", "circle", "monkey")
LIGHT_PRIMITIVES: dict[str, str] = {
    "point_light": "POINT",
    "sun_light": "SUN",
    "spot_light": "SPOT",
    "area_light": "AREA",
}
PRIMITIVES: tuple[str, ...] = (*MESH_PRIMITIVES, "empty", *LIGHT_PRIMITIVES, "camera")
_MODIFIER_OBJECT_TYPES = frozenset({"MESH", "CURVE", "SURFACE", "FONT", "LATTICE", "VOLUME", "CURVES", "POINTCLOUD", "GREASEPENCIL", "GPENCIL"})
_MATERIAL_OBJECT_TYPES = frozenset({"MESH", "CURVE", "SURFACE", "META", "FONT", "VOLUME", "CURVES", "POINTCLOUD", "GREASEPENCIL", "GPENCIL"})
_MAX_SLOTS = 64
# assign_material values: field -> Principled BSDF input. Colors are linear RGB 0..1.
_SURFACE_INPUTS: dict[str, str] = {
    "color": "Base Color", "metallic": "Metallic", "roughness": "Roughness", "alpha": "Alpha",
    "emission": "Emission Color", "emission_strength": "Emission Strength",
}
_MAX_EMISSION_STRENGTH = 1000.0
_MAX_SEGMENTS = 256
SCENE_COLLECTION_ALIASES = frozenset({"", "Scene Collection"})


@dataclass
class ApplyScope:
    """一次预览 / 应用的场景上下文 (主线程)。``created`` 收集本批新建的对象。"""

    scene: Scene
    view_layer: ViewLayer
    created: list[Object] = field(default_factory=list)

    def object(self, name: str, *, what: str) -> Object:
        found = self.scene.objects.get(name)
        if found is None:
            raise SceneChangeError(
                f"{what} '{name}' is not in scene '{self.scene.name}'. "
                + runtime.name_hints((item.name for item in self.scene.objects), label="Objects")
            )
        return found

    def collection(self, name: str) -> Collection:
        root = self.scene.collection
        if name in SCENE_COLLECTION_ALIASES or name == root.name:
            return root
        for candidate in root.children_recursive:
            if candidate.name == name:
                return candidate
        raise SceneChangeError(
            f"Collection '{name}' is not in scene '{self.scene.name}'. "
            + runtime.name_hints((item.name for item in root.children_recursive), label="Collections")
        )

    def default_collection(self) -> Collection:
        return runtime.active_collection(self.view_layer)


@dataclass(frozen=True)
class OpDef:
    fields: frozenset[str]
    normalize: Normalizer
    check: Checker
    hypothetical: Projector
    apply: Applier
    creates: bool = False  # ``object`` 是尚不存在的新名字 (add_primitive), 没有活目标
    spawns: bool = False  # apply 返回一个新对象 (add_primitive / duplicate), 计入 created
    deletes: bool = False
    repeatable: bool = False  # 同一对象可出现多条 (加修改器 / 约束 / 自定义属性 ...)


def _require_type(obj: Object, allowed: frozenset[str] | tuple[str, ...], *, what: str) -> None:
    if obj.type not in allowed:
        raise SceneChangeError(f"Object '{obj.name}' is a {obj.type}; {what} needs one of: {', '.join(sorted(allowed))}")


def _require_editable_data(obj: Object) -> None:
    if obj.data is None or obj.data.library is not None:
        raise SceneChangeError(f"Object '{obj.name}' has no editable data-block")


def _pairs(before: JsonObject, key: str) -> list[list[str]]:
    raw = before.get(key)
    return [list(item) for item in raw] if isinstance(raw, list) else []  # pyright: ignore[reportGeneralTypeIssues]


# ---------------------------------------------------------------------- transform / properties / delete


def _n_transform(raw: Mapping[str, JsonValue], where: str) -> Params:
    params: Params = {}
    if "location" in raw:
        params["location"] = vector(raw["location"], f"{where}.location")
    if "rotation_degrees" in raw:
        params["rotation_degrees"] = vector(raw["rotation_degrees"], f"{where}.rotation_degrees")
    if "scale" in raw:
        params["scale"] = vector(raw["scale"], f"{where}.scale", nonzero=True)
    if not params:
        raise SceneChangeError(f"{where}: transform change has no values")
    return params


def _c_transform(_scope: ApplyScope, obj: Object | None, params: Params) -> JsonObject:
    assert obj is not None
    if obj.animation_data is not None or len(obj.constraints):
        raise SceneChangeError(f"Object '{obj.name}' cannot be transformed: animated or constrained transforms are not supported")
    if "location" in params and any(obj.lock_location):
        raise SceneChangeError(f"Object '{obj.name}' cannot be transformed: location is locked")
    if "rotation_degrees" in params and any(obj.lock_rotation):
        raise SceneChangeError(f"Object '{obj.name}' cannot be transformed: rotation is locked")
    if "scale" in params and any(obj.lock_scale):
        raise SceneChangeError(f"Object '{obj.name}' cannot be transformed: scale is locked")
    return {}


def _h_transform(before: JsonObject, params: Params, _refs: JsonObject) -> JsonObject:
    after = dict(before)
    if "location" in params:
        after["location"] = list(params["location"])  # pyright: ignore[reportArgumentType]
    if "rotation_degrees" in params:
        after["rotation_mode"] = "XYZ"
        after["rotation"] = [math.radians(float(value)) for value in params["rotation_degrees"]]  # pyright: ignore[reportGeneralTypeIssues]
    if "scale" in params:
        after["scale"] = list(params["scale"])  # pyright: ignore[reportArgumentType]
    return after


def _a_transform(_scope: ApplyScope, obj: Object | None, params: Params) -> Object | None:
    assert obj is not None
    if "location" in params:
        obj.location = tuple(params["location"])  # pyright: ignore[reportArgumentType]
    if "rotation_degrees" in params:
        obj.rotation_mode = "XYZ"
        obj.rotation_euler = tuple(math.radians(float(value)) for value in params["rotation_degrees"])  # pyright: ignore[reportGeneralTypeIssues]
    if "scale" in params:
        obj.scale = tuple(params["scale"])  # pyright: ignore[reportArgumentType]
    return obj


def _n_properties(raw: Mapping[str, JsonValue], where: str) -> Params:
    params: Params = {}
    new_name = text(raw, "new_name", where, maximum=MAX_ID_NAME_CHARS)
    if new_name:
        params["new_name"] = new_name
    display_type = enum(raw, "display_type", where, DISPLAY_TYPES)
    if display_type:
        params["display_type"] = display_type
    for flag in ("hide_viewport", "hide_render", "hide_select"):
        value = boolean(raw, flag, where)
        if value is not None:
            params[flag] = value
    if not params:
        raise SceneChangeError(f"{where}: properties change has no values")
    return params


def _c_properties(_scope: ApplyScope, obj: Object | None, params: Params) -> JsonObject:
    assert obj is not None
    new_name = params.get("new_name")
    if isinstance(new_name, str) and new_name != obj.name:
        reason = id_name_too_long(new_name, runtime.max_id_name_bytes())
        if reason:
            raise SceneChangeError(reason)
        if runtime.data_collection("objects").get(new_name) is not None:
            raise SceneChangeError(f"Object name '{new_name}' is already in use")
    return {}


def _h_properties(before: JsonObject, params: Params, _refs: JsonObject) -> JsonObject:
    after = dict(before)
    for key, value in params.items():
        after["name" if key == "new_name" else key] = value
    return after


def _a_properties(_scope: ApplyScope, obj: Object | None, params: Params) -> Object | None:
    assert obj is not None
    if "hide_viewport" in params:
        obj.hide_viewport = bool(params["hide_viewport"])
    if "hide_render" in params:
        obj.hide_render = bool(params["hide_render"])
    if "hide_select" in params:
        obj.hide_select = bool(params["hide_select"])
    if "display_type" in params:
        obj.display_type = str(params["display_type"])
    if "new_name" in params:
        obj.name = str(params["new_name"])
    return obj


def _n_delete(raw: Mapping[str, JsonValue], where: str) -> Params:
    if raw.get("confirm_delete") is not True:
        raise SceneChangeError(f"{where}: delete requires confirm_delete=true")
    return {"confirm_delete": True}


def _c_delete(scope: ApplyScope, obj: Object | None, _params: Params) -> JsonObject:
    assert obj is not None
    return {
        "children": [child.name for child in obj.children],
        "collections": [collection.name for collection in obj.users_collection],
        "is_scene_camera": scope.scene.camera == obj,
        "data_users": int(obj.data.users) if obj.data is not None else 0,
    }


def _h_delete(before: JsonObject, _params: Params, _refs: JsonObject) -> JsonObject:
    return dict(before, deleted=True)


def _a_delete(_scope: ApplyScope, obj: Object | None, _params: Params) -> Object | None:
    # 实际移除由框架在本批末尾用 batch_remove 一次完成 (先改后删, 避免悬空引用)。
    return obj


# ---------------------------------------------------------------------- 层级 / 集合


def _n_reparent(raw: Mapping[str, JsonValue], where: str) -> Params:
    if "parent" not in raw:
        raise SceneChangeError(f"{where}.parent is required (object name, or null to clear)")
    parent = raw["parent"]
    if parent is not None and (not isinstance(parent, str) or not parent.strip()):
        raise SceneChangeError(f"{where}.parent must be an object name or null")
    return {"parent": parent.strip() if isinstance(parent, str) else None, "keep_transform": boolean(raw, "keep_transform", where, default=True)}


def _c_reparent(scope: ApplyScope, obj: Object | None, params: Params) -> JsonObject:
    assert obj is not None
    name = params["parent"]
    if name is None:
        return {"parent_uid": 0}
    target = scope.object(str(name), what="Parent")
    ancestor = target
    while ancestor is not None:
        if ancestor == obj:
            raise SceneChangeError(f"'{target.name}' is '{obj.name}' itself or one of its descendants; parenting would create a loop")
        ancestor = ancestor.parent
    return {"parent_uid": uid(target)}


def _h_reparent(before: JsonObject, params: Params, refs: JsonObject) -> JsonObject:
    return dict(before, parent=params["parent"], parent_uid=refs.get("parent_uid", 0))


def _a_reparent(scope: ApplyScope, obj: Object | None, params: Params) -> Object | None:
    assert obj is not None
    keep = bool(params["keep_transform"])
    name = params["parent"]
    world = obj.matrix_world.copy()
    if name is None:
        obj.parent = None
        if keep:
            obj.matrix_world = world
        return obj
    target = scope.object(str(name), what="Parent")
    obj.parent = target
    if keep:
        obj.matrix_parent_inverse = target.matrix_world.inverted()
    else:
        obj.matrix_parent_inverse.identity()
    return obj


def _n_move_to_collection(raw: Mapping[str, JsonValue], where: str) -> Params:
    return {
        "collection": text(raw, "collection", where, required=True, maximum=MAX_ID_NAME_CHARS),
        "unlink_others": boolean(raw, "unlink_others", where, default=True),
    }


def _c_move_to_collection(scope: ApplyScope, _obj: Object | None, params: Params) -> JsonObject:
    return {"collection_uid": uid(scope.collection(str(params["collection"])))}


def _h_move_to_collection(before: JsonObject, params: Params, _refs: JsonObject) -> JsonObject:
    name = str(params["collection"])
    if params["unlink_others"]:
        return dict(before, collections=[name])
    current = before.get("collections")
    names = {str(item) for item in current} if isinstance(current, list) else set()
    return dict(before, collections=sorted(names | {name}))


def _a_move_to_collection(scope: ApplyScope, obj: Object | None, params: Params) -> Object | None:
    assert obj is not None
    target = scope.collection(str(params["collection"]))
    if obj.name not in target.objects:
        target.objects.link(obj)
    if params["unlink_others"]:
        for collection in list(obj.users_collection):
            if collection != target:
                collection.objects.unlink(obj)
    return obj


# ---------------------------------------------------------------------- 修改器


def _default_name(type_name: str) -> str:
    return type_name.replace("_", " ").title()


def _n_add_modifier(raw: Mapping[str, JsonValue], where: str) -> Params:
    params: Params = {"type": text(raw, "type", where, required=True).upper()}
    name = text(raw, "name", where)
    if name:
        params["name"] = name
    settings = mapping(raw, "settings", where)
    if settings:
        params["settings"] = settings
    return params


def _c_add_modifier(_scope: ApplyScope, obj: Object | None, params: Params) -> JsonObject:
    assert obj is not None
    _require_type(obj, _MODIFIER_OBJECT_TYPES, what="a modifier")
    allowed = runtime.rna_enum_identifiers("Modifier", "type")
    if params["type"] not in allowed:
        raise SceneChangeError(f"modifier type must be one of: {', '.join(allowed)}")
    name = params.get("name")
    if isinstance(name, str) and obj.modifiers.get(name) is not None:
        raise SceneChangeError(f"Object '{obj.name}' already has a modifier named '{name}'")
    return {}


def _h_add_modifier(before: JsonObject, params: Params, _refs: JsonObject) -> JsonObject:
    modifiers = _pairs(before, "modifiers")
    type_name = str(params["type"])
    modifiers.append([str(params.get("name") or _default_name(type_name)), type_name])
    after = dict(before, modifiers=modifiers)
    if "settings" in params:
        after["modifier_settings"] = params["settings"]
    return after


def _a_add_modifier(_scope: ApplyScope, obj: Object | None, params: Params) -> Object | None:
    assert obj is not None
    type_name = str(params["type"])
    modifier = obj.modifiers.new(str(params.get("name") or _default_name(type_name)), type_name)
    if modifier is None:
        raise SceneChangeError(f"Blender refused to add a {type_name} modifier to '{obj.name}'")
    settings = params.get("settings")
    if isinstance(settings, dict):
        assign_settings(modifier, coerce_settings(modifier, settings, "settings"))
    return obj


def _n_edit_modifier(raw: Mapping[str, JsonValue], where: str) -> Params:
    params: Params = {"name": text(raw, "name", where, required=True)}
    new_name = text(raw, "new_name", where)
    settings = mapping(raw, "settings", where)
    if not settings and not new_name:
        raise SceneChangeError(f"{where}: edit_modifier needs settings and/or new_name")
    if settings:
        params["settings"] = settings
    if new_name:
        params["new_name"] = new_name
    return params


def _c_edit_modifier(_scope: ApplyScope, obj: Object | None, params: Params) -> JsonObject:
    assert obj is not None
    modifier = obj.modifiers.get(str(params["name"]))
    if modifier is None:
        raise SceneChangeError(
            f"Object '{obj.name}' has no modifier named '{params['name']}'. "
            + runtime.name_hints((item.name for item in obj.modifiers), label="Modifiers")
        )
    new_name = params.get("new_name")
    if isinstance(new_name, str) and new_name != modifier.name and obj.modifiers.get(new_name) is not None:
        raise SceneChangeError(f"Object '{obj.name}' already has a modifier named '{new_name}'")
    settings = params.get("settings")
    if isinstance(settings, dict):
        coerce_settings(modifier, settings, "settings")
    return {"modifier_type": str(modifier.type)}


def _h_edit_modifier(before: JsonObject, params: Params, refs: JsonObject) -> JsonObject:
    modifiers = _pairs(before, "modifiers")
    for pair in modifiers:
        if pair[0] == params["name"]:
            pair[0] = str(params.get("new_name") or pair[0])
    after = dict(before, modifiers=modifiers)
    if "settings" in params:
        after["modifier_settings"] = params["settings"]
    return after


def _a_edit_modifier(_scope: ApplyScope, obj: Object | None, params: Params) -> Object | None:
    assert obj is not None
    modifier = obj.modifiers.get(str(params["name"]))
    if modifier is None:
        raise SceneChangeError(f"Object '{obj.name}' has no modifier named '{params['name']}'")
    settings = params.get("settings")
    if isinstance(settings, dict):
        assign_settings(modifier, coerce_settings(modifier, settings, "settings"))
    new_name = params.get("new_name")
    if isinstance(new_name, str):
        modifier.name = new_name
    return obj


def _n_named(raw: Mapping[str, JsonValue], where: str) -> Params:
    return {"name": text(raw, "name", where, required=True)}


def _c_remove_modifier(_scope: ApplyScope, obj: Object | None, params: Params) -> JsonObject:
    assert obj is not None
    if obj.modifiers.get(str(params["name"])) is None:
        raise SceneChangeError(
            f"Object '{obj.name}' has no modifier named '{params['name']}'. "
            + runtime.name_hints((item.name for item in obj.modifiers), label="Modifiers")
        )
    return {}


def _h_remove_modifier(before: JsonObject, params: Params, _refs: JsonObject) -> JsonObject:
    return dict(before, modifiers=[pair for pair in _pairs(before, "modifiers") if pair[0] != params["name"]])


def _a_remove_modifier(_scope: ApplyScope, obj: Object | None, params: Params) -> Object | None:
    assert obj is not None
    modifier = obj.modifiers.get(str(params["name"]))
    if modifier is None:
        raise SceneChangeError(f"Object '{obj.name}' has no modifier named '{params['name']}'")
    obj.modifiers.remove(modifier)
    return obj


# ---------------------------------------------------------------------- 材质


def _n_assign_material(raw: Mapping[str, JsonValue], where: str) -> Params:
    params: Params = {
        "material": text(raw, "material", where, required=True, maximum=MAX_ID_NAME_CHARS),
        "slot": integer(raw.get("slot", 0), f"{where}.slot", minimum=0, maximum=_MAX_SLOTS),
        "create": boolean(raw, "create", where, default=False),
    }
    # Kept flat: SceneChange.to_dict() hands the params back to the operator as the request.
    for key in ("color", "emission"):
        if key in raw:
            params[key] = [number(item, f"{where}.{key}", minimum=0.0, maximum=1.0)
                           for item in vector(raw[key], f"{where}.{key}")]
    for key in ("metallic", "roughness", "alpha"):
        if key in raw:
            params[key] = number(raw[key], f"{where}.{key}", minimum=0.0, maximum=1.0)
    if "emission_strength" in raw:
        params["emission_strength"] = number(raw["emission_strength"], f"{where}.emission_strength",
                                             minimum=0.0, maximum=_MAX_EMISSION_STRENGTH)
    return params


def _surface(params: Params) -> JsonObject:
    """The material values an assign_material change sets."""
    return {key: params[key] for key in _SURFACE_INPUTS if key in params}


def _principled(material: Material) -> ShaderNode | None:
    """The Principled BSDF that feeds the active material output, else the first one; found by type."""
    tree = material.node_tree
    if tree is None:
        return None
    nodes = [node for node in tree.nodes if node.type == "BSDF_PRINCIPLED"]
    for output in tree.nodes:
        if output.type == "OUTPUT_MATERIAL" and output.is_active_output:
            links = output.inputs[0].links
            if links and links[0].from_node.type == "BSDF_PRINCIPLED":
                return links[0].from_node
    return nodes[0] if nodes else None


def _c_assign_material(_scope: ApplyScope, obj: Object | None, params: Params) -> JsonObject:
    assert obj is not None
    _require_type(obj, _MATERIAL_OBJECT_TYPES, what="a material")
    _require_editable_data(obj)
    materials = runtime.data_collection("materials")
    material = materials.get(str(params["material"]))
    if material is None and params["create"]:
        reason = id_name_too_long(str(params["material"]), runtime.max_id_name_bytes())
        if reason:
            raise SceneChangeError(reason)
    if material is None and not params["create"]:
        raise SceneChangeError(
            f"Material '{params['material']}' does not exist (set create=true to make it). "
            + runtime.name_hints((item.name for item in materials), label="Materials")
        )
    slot = int(params["slot"])  # pyright: ignore[reportArgumentType]
    if slot > len(obj.material_slots):
        raise SceneChangeError(
            f"Object '{obj.name}' has {len(obj.material_slots)} material slot(s); slot {slot} is out of range "
            f"(use {len(obj.material_slots)} to append)"
        )
    if material is not None and _surface(params):
        if material.library is not None or not material.is_editable:
            raise SceneChangeError(f"Material '{material.name}' is linked or not editable")
        if _principled(material) is None:
            raise SceneChangeError(
                f"Material '{material.name}' has no Principled BSDF to set; edit its nodes with edit_node_graph"
            )
    return {"material_uid": uid(material), "creates_material": material is None}


def _h_assign_material(before: JsonObject, params: Params, _refs: JsonObject) -> JsonObject:
    raw = before.get("materials")
    materials = list(raw) if isinstance(raw, list) else []
    slot = int(params["slot"])  # pyright: ignore[reportArgumentType]
    if slot >= len(materials):
        materials.append(params["material"])
    else:
        materials[slot] = params["material"]
    after = dict(before, materials=materials)
    if _surface(params):
        after["material_surface"] = {str(params["material"]): _surface(params)}
    return after


def _set_surface(material: Material, surface: Mapping[str, JsonValue]) -> None:
    """Set the Principled BSDF inputs and the matching viewport display values."""
    node = _principled(material)
    if node is None:
        raise SceneChangeError(f"Material '{material.name}' has no Principled BSDF to set")
    for key, value in surface.items():
        socket = next((item for item in node.inputs if item.identifier == _SURFACE_INPUTS[key]), None)
        if socket is None:
            raise SceneChangeError(f"The Principled BSDF of '{material.name}' has no {_SURFACE_INPUTS[key]} input")
        socket.default_value = (*value, 1.0) if isinstance(value, list) else value  # pyright: ignore[reportAttributeAccessIssue]
    # Solid shading shows the viewport display values, not the nodes.
    if "color" in surface or "alpha" in surface:
        red, green, blue, alpha = material.diffuse_color
        red, green, blue = surface.get("color", (red, green, blue))  # pyright: ignore[reportGeneralTypeIssues]
        material.diffuse_color = (red, green, blue, float(surface.get("alpha", alpha)))  # pyright: ignore[reportArgumentType]
    if "metallic" in surface:
        material.metallic = float(surface["metallic"])  # pyright: ignore[reportArgumentType]
    if "roughness" in surface:
        material.roughness = float(surface["roughness"])  # pyright: ignore[reportArgumentType]
    if float(surface.get("alpha", 1.0)) < 1.0:  # pyright: ignore[reportArgumentType]
        material.surface_render_method = "BLENDED"


def _a_assign_material(_scope: ApplyScope, obj: Object | None, params: Params) -> Object | None:
    assert obj is not None
    materials = runtime.data_collection("materials")
    name = str(params["material"])
    material = materials.get(name)
    if material is None:
        material = materials.new(name)
        if material.node_tree is None:  # Blender 4 makes a material without nodes.
            material.use_nodes = True  # pyright: ignore[reportAttributeAccessIssue]
    surface = _surface(params)
    if surface:
        _set_surface(material, surface)
    slot = int(params["slot"])  # pyright: ignore[reportArgumentType]
    if slot >= len(obj.material_slots):
        obj.data.materials.append(material)  # pyright: ignore[reportAttributeAccessIssue]
    else:
        obj.material_slots[slot].material = material  # pyright: ignore[reportAttributeAccessIssue]
    return obj


# ---------------------------------------------------------------------- 灯光 / 相机


def _n_set_light(raw: Mapping[str, JsonValue], where: str) -> Params:
    params: Params = {}
    type_name = enum(raw, "type", where, LIGHT_TYPES)
    if type_name:
        params["type"] = type_name
    if "color" in raw:
        params["color"] = [number(item, f"{where}.color", minimum=0.0) for item in vector(raw["color"], f"{where}.color")]
    for key, minimum, maximum in (
        ("energy", 0.0, None),
        ("spot_size_degrees", 1.0, 180.0),
        ("spot_blend", 0.0, 1.0),
        ("shadow_soft_size", 0.0, None),
        ("size", 1e-6, None),
        ("size_y", 1e-6, None),
    ):
        if key in raw:
            params[key] = number(raw[key], f"{where}.{key}", minimum=minimum, maximum=maximum)
    shape = enum(raw, "shape", where, AREA_SHAPES)
    if shape:
        params["shape"] = shape
    if not params:
        raise SceneChangeError(f"{where}: set_light has no values")
    return params


def _c_set_light(_scope: ApplyScope, obj: Object | None, params: Params) -> JsonObject:
    assert obj is not None
    _require_type(obj, ("LIGHT",), what="set_light")
    _require_editable_data(obj)
    resulting = str(params.get("type") or obj.data.type)  # pyright: ignore[reportAttributeAccessIssue]
    if resulting != "SPOT" and ("spot_size_degrees" in params or "spot_blend" in params):
        raise SceneChangeError("spot_size_degrees / spot_blend only apply to SPOT lights (set type: SPOT in the same change)")
    if resulting != "AREA" and any(key in params for key in ("size", "size_y", "shape")):
        raise SceneChangeError("size / size_y / shape only apply to AREA lights (set type: AREA in the same change)")
    return {}


def _h_set_light(before: JsonObject, params: Params, _refs: JsonObject) -> JsonObject:
    raw = before.get("data")
    data = dict(raw) if isinstance(raw, dict) else {}
    for key, value in params.items():
        data["light_type" if key == "type" else key] = value
    return dict(before, data=data)


def _a_set_light(_scope: ApplyScope, obj: Object | None, params: Params) -> Object | None:
    assert obj is not None
    light = obj.data
    if "type" in params:
        light.type = str(params["type"])  # pyright: ignore[reportAttributeAccessIssue]
    if "color" in params:
        light.color = tuple(params["color"])  # pyright: ignore[reportAttributeAccessIssue,reportArgumentType]
    if "energy" in params:
        light.energy = float(params["energy"])  # pyright: ignore[reportAttributeAccessIssue,reportArgumentType]
    if "shadow_soft_size" in params:
        light.shadow_soft_size = float(params["shadow_soft_size"])  # pyright: ignore[reportAttributeAccessIssue,reportArgumentType]
    if "spot_size_degrees" in params:
        light.spot_size = math.radians(float(params["spot_size_degrees"]))  # pyright: ignore[reportAttributeAccessIssue,reportArgumentType]
    if "spot_blend" in params:
        light.spot_blend = float(params["spot_blend"])  # pyright: ignore[reportAttributeAccessIssue,reportArgumentType]
    if "shape" in params:
        light.shape = str(params["shape"])  # pyright: ignore[reportAttributeAccessIssue]
    if "size" in params:
        light.size = float(params["size"])  # pyright: ignore[reportAttributeAccessIssue,reportArgumentType]
    if "size_y" in params:
        light.size_y = float(params["size_y"])  # pyright: ignore[reportAttributeAccessIssue,reportArgumentType]
    return obj


def _n_set_camera(raw: Mapping[str, JsonValue], where: str) -> Params:
    params: Params = {}
    type_name = enum(raw, "type", where, CAMERA_TYPES)
    if type_name:
        params["type"] = type_name
    for key, minimum, maximum in (
        ("lens", 1.0, 5000.0),
        ("ortho_scale", 1e-3, None),
        ("clip_start", 1e-6, None),
        ("clip_end", 1e-6, None),
        ("sensor_width", 1.0, 1000.0),
    ):
        if key in raw:
            params[key] = number(raw[key], f"{where}.{key}", minimum=minimum, maximum=maximum)
    dof_raw = mapping(raw, "dof", where)
    if dof_raw:
        dof: Params = {}
        for key in dof_raw:
            if key not in {"enabled", "focus_distance", "focus_object", "fstop"}:
                raise SceneChangeError(f"{where}.dof has unsupported field '{key}'")
        enabled = boolean(dof_raw, "enabled", f"{where}.dof")
        if enabled is not None:
            dof["enabled"] = enabled
        if "focus_distance" in dof_raw:
            dof["focus_distance"] = number(dof_raw["focus_distance"], f"{where}.dof.focus_distance", minimum=0.0)
        if "fstop" in dof_raw:
            dof["fstop"] = number(dof_raw["fstop"], f"{where}.dof.fstop", minimum=0.1)
        if "focus_object" in dof_raw:
            focus = dof_raw["focus_object"]
            if focus is not None and (not isinstance(focus, str) or not focus.strip()):
                raise SceneChangeError(f"{where}.dof.focus_object must be an object name or null")
            dof["focus_object"] = focus.strip() if isinstance(focus, str) else None
        params["dof"] = dof
    make_active = boolean(raw, "make_active", where)
    if make_active is not None:
        params["make_active"] = make_active
    if not params:
        raise SceneChangeError(f"{where}: set_camera has no values")
    return params


def _c_set_camera(scope: ApplyScope, obj: Object | None, params: Params) -> JsonObject:
    assert obj is not None
    _require_type(obj, ("CAMERA",), what="set_camera")
    _require_editable_data(obj)
    camera = obj.data
    start = float(params.get("clip_start", camera.clip_start))  # pyright: ignore[reportAttributeAccessIssue,reportArgumentType]
    end = float(params.get("clip_end", camera.clip_end))  # pyright: ignore[reportAttributeAccessIssue,reportArgumentType]
    if start >= end:
        raise SceneChangeError(f"clip_start ({start:g}) must be smaller than clip_end ({end:g})")
    refs: JsonObject = {}
    dof = params.get("dof")
    if isinstance(dof, dict) and isinstance(dof.get("focus_object"), str):
        target = scope.object(str(dof["focus_object"]), what="Focus object")
        if target == obj:
            raise SceneChangeError("a camera cannot focus on itself")
        refs["focus_object_uid"] = uid(target)
    return refs


def _h_set_camera(before: JsonObject, params: Params, _refs: JsonObject) -> JsonObject:
    raw = before.get("data")
    data = dict(raw) if isinstance(raw, dict) else {}
    for key, value in params.items():
        if key == "type":
            data["camera_type"] = value
        elif key == "dof" and isinstance(value, dict):
            current = data.get("dof")
            merged = dict(current) if isinstance(current, dict) else {}
            merged.update(value)
            data["dof"] = merged
        elif key != "make_active":
            data[key] = value
    after = dict(before, data=data)
    if params.get("make_active"):
        after["scene_camera"] = True
    return after


def _a_set_camera(scope: ApplyScope, obj: Object | None, params: Params) -> Object | None:
    assert obj is not None
    camera = obj.data
    if "type" in params:
        camera.type = str(params["type"])  # pyright: ignore[reportAttributeAccessIssue]
    if "lens" in params:
        camera.lens = float(params["lens"])  # pyright: ignore[reportAttributeAccessIssue,reportArgumentType]
    if "ortho_scale" in params:
        camera.ortho_scale = float(params["ortho_scale"])  # pyright: ignore[reportAttributeAccessIssue,reportArgumentType]
    if "clip_start" in params:
        camera.clip_start = float(params["clip_start"])  # pyright: ignore[reportAttributeAccessIssue,reportArgumentType]
    if "clip_end" in params:
        camera.clip_end = float(params["clip_end"])  # pyright: ignore[reportAttributeAccessIssue,reportArgumentType]
    if "sensor_width" in params:
        camera.sensor_width = float(params["sensor_width"])  # pyright: ignore[reportAttributeAccessIssue,reportArgumentType]
    dof = params.get("dof")
    if isinstance(dof, dict):
        settings = camera.dof  # pyright: ignore[reportAttributeAccessIssue]
        if "enabled" in dof:
            settings.use_dof = bool(dof["enabled"])
        if "focus_distance" in dof:
            settings.focus_distance = float(dof["focus_distance"])  # pyright: ignore[reportArgumentType]
        if "fstop" in dof:
            settings.aperture_fstop = float(dof["fstop"])  # pyright: ignore[reportArgumentType]
        if "focus_object" in dof:
            focus = dof["focus_object"]
            settings.focus_object = scope.object(str(focus), what="Focus object") if isinstance(focus, str) else None
    if params.get("make_active"):
        scope.scene.camera = obj
    return obj


# ---------------------------------------------------------------------- 新建对象


def _n_add_primitive(raw: Mapping[str, JsonValue], where: str) -> Params:
    params: Params = {
        "primitive": enum(raw, "primitive", where, PRIMITIVES, required=True),
        "size": number(raw.get("size", 2.0), f"{where}.size", minimum=1e-4, maximum=1e6),
        "segments": integer(raw.get("segments", 32), f"{where}.segments", minimum=3, maximum=_MAX_SEGMENTS),
        "rings": integer(raw.get("rings", 16), f"{where}.rings", minimum=3, maximum=_MAX_SEGMENTS),
        "subdivisions": integer(raw.get("subdivisions", 2), f"{where}.subdivisions", minimum=1, maximum=6),
    }
    for key, nonzero in (("location", False), ("rotation_degrees", False), ("scale", True)):
        if key in raw:
            params[key] = vector(raw[key], f"{where}.{key}", nonzero=nonzero)
    collection = text(raw, "collection", where, maximum=MAX_ID_NAME_CHARS)
    if collection:
        params["collection"] = collection
    return params


def _object_type_for(primitive: str) -> str:
    if primitive in MESH_PRIMITIVES:
        return "MESH"
    if primitive in LIGHT_PRIMITIVES:
        return "LIGHT"
    return primitive.upper()


def _c_new_object_name(scope: ApplyScope, name: str) -> None:
    reason = id_name_too_long(name, runtime.max_id_name_bytes())
    if reason:
        raise SceneChangeError(reason)
    if runtime.data_collection("objects").get(name) is not None:
        raise SceneChangeError(f"Object name '{name}' is already in use")
    if any(item.name == name for item in scope.created):
        raise SceneChangeError(f"Object name '{name}' is created twice in this batch")


def _c_add_primitive(scope: ApplyScope, _obj: Object | None, params: Params) -> JsonObject:
    _c_new_object_name(scope, str(params["object"]))
    refs: JsonObject = {}
    collection = params.get("collection")
    if isinstance(collection, str):
        refs["collection_uid"] = uid(scope.collection(collection))
        refs["collection"] = collection
    else:
        refs["collection"] = scope.default_collection().name
    return refs


def _h_add_primitive(before: JsonObject, params: Params, refs: JsonObject) -> JsonObject:
    primitive = str(params["primitive"])
    return {
        "exists": True,
        "name": before.get("name"),
        "type": _object_type_for(primitive),
        "primitive": primitive,
        "size": params["size"],
        "location": params.get("location", [0.0, 0.0, 0.0]),
        "rotation_degrees": params.get("rotation_degrees", [0.0, 0.0, 0.0]),
        "scale": params.get("scale", [1.0, 1.0, 1.0]),
        "collections": [refs.get("collection")],
    }


def _place(obj: Object, params: Params) -> None:
    if "location" in params:
        obj.location = tuple(params["location"])  # pyright: ignore[reportArgumentType]
    if "rotation_degrees" in params:
        obj.rotation_euler = tuple(math.radians(float(value)) for value in params["rotation_degrees"])  # pyright: ignore[reportGeneralTypeIssues]
    if "scale" in params:
        obj.scale = tuple(params["scale"])  # pyright: ignore[reportArgumentType]


def _a_add_primitive(scope: ApplyScope, _obj: Object | None, params: Params) -> Object | None:
    name = str(params["object"])
    primitive = str(params["primitive"])
    size = float(params["size"])  # pyright: ignore[reportArgumentType]
    objects = runtime.data_collection("objects")
    if primitive in MESH_PRIMITIVES:
        mesh = runtime.new_primitive_mesh(
            name,
            primitive,
            size=size,
            segments=int(params["segments"]),  # pyright: ignore[reportArgumentType]
            rings=int(params["rings"]),  # pyright: ignore[reportArgumentType]
            subdivisions=int(params["subdivisions"]),  # pyright: ignore[reportArgumentType]
        )
        obj = objects.new(name, mesh)
    elif primitive == "empty":
        obj = objects.new(name, None)
        obj.empty_display_size = size / 2.0
    elif primitive in LIGHT_PRIMITIVES:
        light = runtime.data_collection("lights").new(name, LIGHT_PRIMITIVES[primitive])  # pyright: ignore[reportCallIssue]
        obj = objects.new(name, light)
    else:
        obj = objects.new(name, runtime.data_collection("cameras").new(name))
    collection = params.get("collection")
    target = scope.collection(collection) if isinstance(collection, str) else scope.default_collection()
    target.objects.link(obj)
    _place(obj, params)
    scope.created.append(obj)
    return obj


def _n_duplicate(raw: Mapping[str, JsonValue], where: str) -> Params:
    params: Params = {
        "new_name": text(raw, "new_name", where, required=True, maximum=MAX_ID_NAME_CHARS),
        "linked": boolean(raw, "linked", where, default=False),
    }
    if "location" in raw:
        params["location"] = vector(raw["location"], f"{where}.location")
    collection = text(raw, "collection", where, maximum=MAX_ID_NAME_CHARS)
    if collection:
        params["collection"] = collection
    return params


def _c_duplicate(scope: ApplyScope, obj: Object | None, params: Params) -> JsonObject:
    assert obj is not None
    _c_new_object_name(scope, str(params["new_name"]))
    refs: JsonObject = {}
    collection = params.get("collection")
    if isinstance(collection, str):
        refs["collection_uid"] = uid(scope.collection(collection))
    return refs


def _h_duplicate(before: JsonObject, params: Params, _refs: JsonObject) -> JsonObject:
    after = dict(before, name=params["new_name"], session_uid=0, children=[], duplicated_from=before.get("name"))
    if "location" in params:
        after["location"] = params["location"]
    if "collection" in params:
        after["collections"] = [params["collection"]]
    after["shares_data"] = bool(params["linked"])
    return after


def _a_duplicate(scope: ApplyScope, obj: Object | None, params: Params) -> Object | None:
    assert obj is not None
    copy = obj.copy()
    if obj.data is not None and not params["linked"]:
        copy.data = obj.data.copy()
    copy.name = str(params["new_name"])
    collection = params.get("collection")
    if isinstance(collection, str):
        scope.collection(collection).objects.link(copy)
    else:
        owners = list(obj.users_collection) or [scope.default_collection()]
        for owner in owners:
            owner.objects.link(copy)
    if "location" in params:
        copy.location = tuple(params["location"])  # pyright: ignore[reportArgumentType]
    scope.created.append(copy)
    return copy


# ---------------------------------------------------------------------- 约束


def _n_add_constraint(raw: Mapping[str, JsonValue], where: str) -> Params:
    params: Params = {"type": text(raw, "type", where, required=True).upper()}
    for key in ("name", "target", "subtarget"):
        value = text(raw, key, where, maximum=MAX_ID_NAME_CHARS if key == "target" else MAX_NAME_CHARS)
        if value:
            params[key] = value
    settings = mapping(raw, "settings", where)
    if settings:
        params["settings"] = settings
    return params


def _c_add_constraint(scope: ApplyScope, obj: Object | None, params: Params) -> JsonObject:
    assert obj is not None
    allowed = runtime.rna_enum_identifiers("Constraint", "type")
    if params["type"] not in allowed:
        raise SceneChangeError(f"constraint type must be one of: {', '.join(allowed)}")
    name = params.get("name")
    if isinstance(name, str) and obj.constraints.get(name) is not None:
        raise SceneChangeError(f"Object '{obj.name}' already has a constraint named '{name}'")
    refs: JsonObject = {}
    target = params.get("target")
    if isinstance(target, str):
        target_obj = scope.object(target, what="Constraint target")
        if target_obj == obj:
            raise SceneChangeError("a constraint cannot target its own object")
        refs["target_uid"] = uid(target_obj)
    return refs


def _h_add_constraint(before: JsonObject, params: Params, _refs: JsonObject) -> JsonObject:
    constraints = _pairs(before, "constraints")
    type_name = str(params["type"])
    constraints.append([str(params.get("name") or _default_name(type_name)), type_name])
    return dict(before, constraints=constraints)


def _a_add_constraint(scope: ApplyScope, obj: Object | None, params: Params) -> Object | None:
    assert obj is not None
    constraint = obj.constraints.new(str(params["type"]))
    name = params.get("name")
    if isinstance(name, str):
        constraint.name = name
    identifiers = {str(prop.identifier) for prop in constraint.bl_rna.properties}
    for key in ("target", "subtarget"):
        value = params.get(key)
        if not isinstance(value, str):
            continue
        if key not in identifiers:
            raise SceneChangeError(f"{constraint.type} constraints have no '{key}' setting")
        if key == "target":
            constraint.target = scope.object(value, what="Constraint target")  # pyright: ignore[reportAttributeAccessIssue]
        else:
            constraint.subtarget = value  # pyright: ignore[reportAttributeAccessIssue]
    settings = params.get("settings")
    if isinstance(settings, dict):
        assign_settings(constraint, coerce_settings(constraint, settings, "settings"))
    return obj


def _c_remove_constraint(_scope: ApplyScope, obj: Object | None, params: Params) -> JsonObject:
    assert obj is not None
    if obj.constraints.get(str(params["name"])) is None:
        raise SceneChangeError(
            f"Object '{obj.name}' has no constraint named '{params['name']}'. "
            + runtime.name_hints((item.name for item in obj.constraints), label="Constraints")
        )
    return {}


def _h_remove_constraint(before: JsonObject, params: Params, _refs: JsonObject) -> JsonObject:
    return dict(before, constraints=[pair for pair in _pairs(before, "constraints") if pair[0] != params["name"]])


def _a_remove_constraint(_scope: ApplyScope, obj: Object | None, params: Params) -> Object | None:
    assert obj is not None
    constraint = obj.constraints.get(str(params["name"]))
    if constraint is None:
        raise SceneChangeError(f"Object '{obj.name}' has no constraint named '{params['name']}'")
    obj.constraints.remove(constraint)
    return obj


# ---------------------------------------------------------------------- 自定义属性


def _n_set_custom_prop(raw: Mapping[str, JsonValue], where: str) -> Params:
    key = text(raw, "key", where, required=True)
    if key.startswith(("_", "bas_")):
        raise SceneChangeError(f"{where}.key must not start with '_' (reserved by Blender) or 'bas_' (reserved by InfHeartOS)")
    remove = boolean(raw, "remove", where, default=False)
    params: Params = {"key": key, "remove": remove}
    if remove:
        if "value" in raw:
            raise SceneChangeError(f"{where}: give either value or remove=true, not both")
        return params
    if "value" not in raw:
        raise SceneChangeError(f"{where}.value is required unless remove=true")
    params["value"] = custom_value(raw["value"], f"{where}.value")
    return params


def _c_set_custom_prop(_scope: ApplyScope, obj: Object | None, params: Params) -> JsonObject:
    assert obj is not None
    if params["remove"] and str(params["key"]) not in obj.keys():
        raise SceneChangeError(f"Object '{obj.name}' has no custom property '{params['key']}'")
    return {}


def _h_set_custom_prop(before: JsonObject, params: Params, _refs: JsonObject) -> JsonObject:
    raw = before.get("custom_props")
    props = dict(raw) if isinstance(raw, dict) else {}
    key = str(params["key"])
    if params["remove"]:
        props.pop(key, None)
    else:
        props[key] = params["value"]
    return dict(before, custom_props=props)


def _a_set_custom_prop(_scope: ApplyScope, obj: Object | None, params: Params) -> Object | None:
    assert obj is not None
    key = str(params["key"])
    if params["remove"]:
        del obj[key]
    else:
        obj[key] = params["value"]
    return obj


# ---------------------------------------------------------------------- 表


OPS: dict[str, OpDef] = {
    "transform": OpDef(frozenset({"location", "rotation_degrees", "scale"}), _n_transform, _c_transform, _h_transform, _a_transform),
    "properties": OpDef(
        frozenset({"new_name", "hide_viewport", "hide_render", "hide_select", "display_type"}),
        _n_properties, _c_properties, _h_properties, _a_properties,
    ),
    "delete": OpDef(frozenset({"confirm_delete"}), _n_delete, _c_delete, _h_delete, _a_delete, deletes=True),
    "reparent": OpDef(frozenset({"parent", "keep_transform"}), _n_reparent, _c_reparent, _h_reparent, _a_reparent),
    "move_to_collection": OpDef(
        frozenset({"collection", "unlink_others"}), _n_move_to_collection, _c_move_to_collection, _h_move_to_collection, _a_move_to_collection,
    ),
    "add_modifier": OpDef(frozenset({"type", "name", "settings"}), _n_add_modifier, _c_add_modifier, _h_add_modifier, _a_add_modifier, repeatable=True),
    "edit_modifier": OpDef(frozenset({"name", "settings", "new_name"}), _n_edit_modifier, _c_edit_modifier, _h_edit_modifier, _a_edit_modifier, repeatable=True),
    "remove_modifier": OpDef(frozenset({"name"}), _n_named, _c_remove_modifier, _h_remove_modifier, _a_remove_modifier, repeatable=True),
    "assign_material": OpDef(
        frozenset({"material", "slot", "create", *_SURFACE_INPUTS}),
        _n_assign_material, _c_assign_material, _h_assign_material, _a_assign_material, repeatable=True,
    ),
    "set_light": OpDef(
        frozenset({"type", "color", "energy", "spot_size_degrees", "spot_blend", "shadow_soft_size", "size", "size_y", "shape"}),
        _n_set_light, _c_set_light, _h_set_light, _a_set_light,
    ),
    "set_camera": OpDef(
        frozenset({"type", "lens", "ortho_scale", "clip_start", "clip_end", "sensor_width", "dof", "make_active"}),
        _n_set_camera, _c_set_camera, _h_set_camera, _a_set_camera,
    ),
    "add_primitive": OpDef(
        frozenset({"primitive", "size", "segments", "rings", "subdivisions", "location", "rotation_degrees", "scale", "collection"}),
        _n_add_primitive, _c_add_primitive, _h_add_primitive, _a_add_primitive, creates=True, spawns=True,
    ),
    "duplicate": OpDef(frozenset({"new_name", "linked", "location", "collection"}), _n_duplicate, _c_duplicate, _h_duplicate, _a_duplicate, spawns=True),
    "add_constraint": OpDef(
        frozenset({"type", "name", "target", "subtarget", "settings"}), _n_add_constraint, _c_add_constraint, _h_add_constraint, _a_add_constraint, repeatable=True,
    ),
    "remove_constraint": OpDef(frozenset({"name"}), _n_named, _c_remove_constraint, _h_remove_constraint, _a_remove_constraint, repeatable=True),
    "set_custom_prop": OpDef(frozenset({"key", "value", "remove"}), _n_set_custom_prop, _c_set_custom_prop, _h_set_custom_prop, _a_set_custom_prop, repeatable=True),
}

__all__ = [
    "AREA_SHAPES",
    "CAMERA_TYPES",
    "DISPLAY_TYPES",
    "LIGHT_TYPES",
    "MESH_PRIMITIVES",
    "OPS",
    "PRIMITIVES",
    "ApplyScope",
    "OpDef",
]
