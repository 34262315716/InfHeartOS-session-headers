"""场景级设置工具: 渲染 / 采样 / 帧 / 单位 / 色彩管理 / World / 相机的读取与批量修改。

此前这些设置只能靠 ``run_python`` 改, 没有 undo 保障也没有预校验。这里用一张
白名单表 (``SETTINGS``) 描述可读写的设置: 大多数是 scene 下的 RNA 路径
(``render.resolution_x`` / ``cycles.samples`` ...), 少数是需要解析数据块的特殊键
(``camera`` / ``world`` / ``new_world`` / ``world.strength`` / ``world.color``)。

``edit_scene_settings`` 经 ``bas.agent_data_changes`` (kind ``scene_settings``) 执行,
一批设置是一个原生 Undo 步骤; 首个失败处停止, 已应用部分保留并在 ``error``
指出失败的键 (与节点 / 关键帧 / 结构化场景修改一致)。枚举值不在客户端硬编码:
交给 Blender 校验, 出错时把 RNA 报错 (含合法值列表) 原样回给模型。

HDRI / 复杂 World 节点图请用 ``edit_node_graph(kind="world")``。模块顶层不 import bpy。
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from . import runtime
from .json_types import JsonObject, JsonValue
from .spec import INSPECT_ACTION, SCENE_EDIT_ACTION, ToolContext, ToolOutcome, ToolSpec, object_schema

if TYPE_CHECKING:
    from bpy.types import Context, NodeInputs, Scene, World, bpy_struct

GET_SCENE_SETTINGS = "get_scene_settings"
EDIT_SCENE_SETTINGS = "edit_scene_settings"

_MAX_SETTINGS = 48
_MAX_STRING_CHARS = 512
_MAX_FRAME = 1_048_574
_MAX_DIMENSION = 65_536
_MAX_SAMPLES = 1_000_000


class SceneSettingsError(ValueError):
    """请求的键 / 值不成立, 或 Blender 拒绝了这个值。"""


@dataclass(frozen=True)
class Setting:
    """一条可读写设置: ``kind`` 决定值的 JSON 形态与转换, ``path`` 为空表示特殊键。"""

    kind: str  # int | float | bool | str | enum | color | object | world
    path: str
    group: str
    description: str
    minimum: float | None = None
    maximum: float | None = None


SETTINGS: dict[str, Setting] = {
    # 渲染
    "render.engine": Setting("enum", "render.engine", "render", "Render engine identifier (BLENDER_EEVEE_NEXT, CYCLES, BLENDER_WORKBENCH; enum errors list the available ones)."),
    "render.resolution_x": Setting("int", "render.resolution_x", "render", "Output width in pixels.", 4, _MAX_DIMENSION),
    "render.resolution_y": Setting("int", "render.resolution_y", "render", "Output height in pixels.", 4, _MAX_DIMENSION),
    "render.resolution_percentage": Setting("int", "render.resolution_percentage", "render", "Resolution scale percentage.", 1, 100),
    "render.fps": Setting("int", "render.fps", "render", "Frames per second (integer part; use fps_base for fractional rates).", 1, 240),
    "render.fps_base": Setting("float", "render.fps_base", "render", "Frame rate divisor (1.001 for 29.97 fps).", 0.1, 120.0),
    "render.film_transparent": Setting("bool", "render.film_transparent", "render", "Transparent background in renders."),
    "render.use_motion_blur": Setting("bool", "render.use_motion_blur", "render", "Motion blur."),
    "render.filepath": Setting("str", "render.filepath", "render", "Output path for animation renders (// = relative to the blend file)."),
    "render.image_settings.file_format": Setting("enum", "render.image_settings.file_format", "render", "Output format (PNG, JPEG, OPEN_EXR, FFMPEG ...)."),
    "render.image_settings.color_mode": Setting("enum", "render.image_settings.color_mode", "render", "BW, RGB or RGBA (availability depends on the format)."),
    "render.image_settings.color_depth": Setting("enum", "render.image_settings.color_depth", "render", "Bit depth identifier (8, 16, 32 depending on the format)."),
    # 采样
    "cycles.samples": Setting("int", "cycles.samples", "sampling", "Cycles render samples.", 1, _MAX_SAMPLES),
    "cycles.preview_samples": Setting("int", "cycles.preview_samples", "sampling", "Cycles viewport samples (0 = unlimited).", 0, _MAX_SAMPLES),
    "cycles.use_adaptive_sampling": Setting("bool", "cycles.use_adaptive_sampling", "sampling", "Cycles adaptive sampling."),
    "cycles.use_denoising": Setting("bool", "cycles.use_denoising", "sampling", "Cycles render denoising."),
    "cycles.device": Setting("enum", "cycles.device", "sampling", "CPU or GPU."),
    "eevee.taa_render_samples": Setting("int", "eevee.taa_render_samples", "sampling", "EEVEE render samples.", 1, _MAX_SAMPLES),
    "eevee.taa_samples": Setting("int", "eevee.taa_samples", "sampling", "EEVEE viewport samples (0 = unlimited).", 0, _MAX_SAMPLES),
    # 帧
    "frame_start": Setting("int", "frame_start", "frames", "First frame.", 0, _MAX_FRAME),
    "frame_end": Setting("int", "frame_end", "frames", "Last frame.", 0, _MAX_FRAME),
    "frame_step": Setting("int", "frame_step", "frames", "Frame step.", 1, 100),
    "frame_current": Setting("int", "frame_current", "frames", "Current frame (evaluates the scene).", 0, _MAX_FRAME),
    # 单位
    "unit_settings.system": Setting("enum", "unit_settings.system", "units", "NONE, METRIC or IMPERIAL."),
    "unit_settings.scale_length": Setting("float", "unit_settings.scale_length", "units", "Unit scale.", 0.00001, 100_000.0),
    "unit_settings.length_unit": Setting("enum", "unit_settings.length_unit", "units", "Length unit identifier (ADAPTIVE, METERS, CENTIMETERS, ...)."),
    "unit_settings.rotation_unit": Setting("enum", "unit_settings.rotation_unit", "units", "DEGREES or RADIANS."),
    # 色彩管理
    "view_settings.view_transform": Setting("enum", "view_settings.view_transform", "color_management", "View transform (Standard, AgX, Filmic, ...)."),
    "view_settings.look": Setting("enum", "view_settings.look", "color_management", "Look identifier ('None' or one of the transform's looks)."),
    "view_settings.exposure": Setting("float", "view_settings.exposure", "color_management", "Exposure in stops.", -32.0, 32.0),
    "view_settings.gamma": Setting("float", "view_settings.gamma", "color_management", "Gamma.", 0.0, 5.0),
    # 特殊键
    "camera": Setting("object", "", "camera", "Name of the CAMERA object to make the scene camera."),
    "world": Setting("world", "", "world", "Name of an existing World to assign to the scene."),
    "new_world": Setting("str", "", "world", "Create a node-based World with this name and assign it."),
    "world.strength": Setting("float", "", "world", "Background node Strength of the scene World (nodes required).", 0.0, 1_000_000.0),
    "world.color": Setting("color", "", "world", "Background color as [r, g, b] in linear 0..1 (Background node when the World uses nodes, else world.color)."),
}
_GROUPS: tuple[str, ...] = ("render", "sampling", "frames", "units", "color_management", "world", "camera")


# ---------------------------------------------------------------------- 纯规范化


@dataclass(frozen=True)
class SettingChange:
    key: str
    value: JsonValue

    def to_dict(self) -> JsonObject:
        return {"key": self.key, "value": self.value}


def _finite_number(value: JsonValue, *, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise SceneSettingsError(f"{where} must be a finite number")
    return float(value)


def _check_bounds(setting: Setting, number: float, *, where: str) -> None:
    if setting.minimum is not None and number < setting.minimum:
        raise SceneSettingsError(f"{where} must be at least {setting.minimum:g}")
    if setting.maximum is not None and number > setting.maximum:
        raise SceneSettingsError(f"{where} must be at most {setting.maximum:g}")


def normalize_settings(raw: JsonValue) -> tuple[SettingChange, ...]:
    """校验公开 JSON (``{key: value}``), 返回按给定顺序排列的变更。"""
    if not isinstance(raw, dict) or not raw:
        raise SceneSettingsError("settings must be a non-empty object of key -> value")
    if len(raw) > _MAX_SETTINGS:
        raise SceneSettingsError(f"settings may contain at most {_MAX_SETTINGS} keys")
    changes: list[SettingChange] = []
    for key, value in raw.items():
        name = str(key)
        setting = SETTINGS.get(name)
        if setting is None:
            raise SceneSettingsError(f"Unknown setting '{name}'. " + runtime.name_hints(SETTINGS, label="Known settings"))
        where = f"settings['{name}']"
        changes.append(SettingChange(name, _normalize_value(setting, value, where=where)))
    return tuple(changes)


def _normalize_value(setting: Setting, value: JsonValue, *, where: str) -> JsonValue:
    kind = setting.kind
    if kind == "int":
        number = _finite_number(value, where=where)
        if number != int(number):
            raise SceneSettingsError(f"{where} must be an integer")
        _check_bounds(setting, number, where=where)
        return int(number)
    if kind == "float":
        number = _finite_number(value, where=where)
        _check_bounds(setting, number, where=where)
        return number
    if kind == "bool":
        if not isinstance(value, bool):
            raise SceneSettingsError(f"{where} must be true or false")
        return value
    if kind in {"str", "enum", "object", "world"}:
        if not isinstance(value, str) or not value.strip():
            raise SceneSettingsError(f"{where} must be a non-empty string")
        if len(value) > _MAX_STRING_CHARS:
            raise SceneSettingsError(f"{where} is longer than {_MAX_STRING_CHARS} characters")
        return value.strip() if kind != "str" else value
    if kind == "color":
        if not isinstance(value, list) or len(value) != 3:
            raise SceneSettingsError(f"{where} must be [r, g, b]")
        channels = [_finite_number(item, where=where) for item in value]
        if any(channel < 0.0 for channel in channels):
            raise SceneSettingsError(f"{where} channels must be >= 0")
        return channels
    raise SceneSettingsError(f"{where} has an unsupported kind {kind!r}")


# ---------------------------------------------------------------------- 主线程读取


def _resolve_value(scene: Scene, path: str) -> JsonValue:
    """按 RNA 路径读值; 中间层缺失 (如未启用 Cycles) 或属性不存在抛 SceneSettingsError。"""
    try:
        value = scene.path_resolve(path)
    except (AttributeError, ValueError) as exc:
        raise SceneSettingsError(f"'{path}' is not available in this Blender ({exc})") from exc
    return runtime.to_jsonable(value)  # pyright: ignore[reportArgumentType, reportReturnType]


def _resolve_parent(scene: Scene, path: str) -> tuple[bpy_struct, str]:
    """``a.b.c`` → (scene.a.b, "c") 供 setattr 使用。"""
    head, _sep, prop = path.rpartition(".")
    if not head:
        return scene, prop
    try:
        parent = scene.path_resolve(head)
    except (AttributeError, ValueError) as exc:
        raise SceneSettingsError(f"'{head}' is not available in this Blender ({exc})") from exc
    return parent, prop


def _read(scene: Scene, setting: Setting, key: str) -> JsonValue:
    if setting.path:
        return _resolve_value(scene, setting.path)
    if key == "camera":
        return scene.camera.name if scene.camera is not None else None
    if key in {"world", "new_world"}:
        return scene.world.name if scene.world is not None else None
    background = _background_inputs(scene.world) if scene.world is not None else None
    if key == "world.strength":
        return float(background["Strength"].default_value) if background is not None else None
    if key == "world.color":
        if background is not None:
            return runtime.floats(background["Color"].default_value)[:3]
        return runtime.floats(scene.world.color) if scene.world is not None else None
    return None


def _background_inputs(world: World) -> NodeInputs | None:
    """World 节点树里首个 Background 节点的 inputs; 不用节点或没有该节点时为 None。"""
    if not world.use_nodes or world.node_tree is None:
        return None
    for node in world.node_tree.nodes:
        if node.bl_idname == "ShaderNodeBackground":
            return node.inputs
    return None


def read_scene_settings(scene: Scene) -> JsonObject:
    """主线程调用: 全部白名单设置按分组读取; 不可用的项记为 null 并列在 ``unavailable``。"""
    groups: dict[str, JsonObject] = {group: {} for group in _GROUPS}
    unavailable: list[str] = []
    for key, setting in SETTINGS.items():
        if key == "new_world":
            continue
        try:
            groups[setting.group][key] = _read(scene, setting, key)
        except SceneSettingsError:
            groups[setting.group][key] = None
            unavailable.append(key)
    world = scene.world
    groups["world"]["use_nodes"] = bool(world.use_nodes) if world is not None else None
    groups["camera"]["cameras"] = sorted(obj.name for obj in scene.objects if obj.type == "CAMERA")[:50]
    result: JsonObject = {"scene": scene.name, **groups, "unavailable": unavailable}
    engines = _render_engines()
    if engines:
        result["render"]["available_engines"] = engines
    result["worlds"] = sorted(item.name for item in runtime.data_collection("worlds"))[:50]
    return result


def _render_engines() -> list[str]:
    try:
        return list(runtime.rna_enum_identifiers("RenderSettings", "engine"))
    except (AttributeError, KeyError, TypeError):
        return []


def get_scene_settings(_args: JsonObject, _context: ToolContext) -> ToolOutcome:
    scene, _view_layer = runtime.resolve_scene_and_view_layer()
    return ToolOutcome(data=read_scene_settings(scene))


# ---------------------------------------------------------------------- 主线程修改


def _apply(scene: Scene, change: SettingChange) -> JsonObject:
    setting = SETTINGS[change.key]
    before = _read(scene, setting, change.key)
    if setting.path:
        parent, prop = _resolve_parent(scene, setting.path)
        try:
            if change.key == "frame_current":
                scene.frame_set(int(change.value))
            else:
                setattr(parent, prop, change.value)
        except (AttributeError, TypeError, ValueError) as exc:
            # Blender 的枚举 / 范围报错自带合法值, 原样交给模型。
            raise SceneSettingsError(str(exc)) from exc
    elif change.key == "camera":
        obj = runtime.data_collection("objects").get(str(change.value))
        if obj is None or obj.type != "CAMERA":
            cameras = (item.name for item in scene.objects if item.type == "CAMERA")
            raise SceneSettingsError(f"'{change.value}' is not a camera object. " + runtime.name_hints(cameras, label="Cameras"))
        scene.camera = obj
    elif change.key == "world":
        worlds = runtime.data_collection("worlds")
        world = worlds.get(str(change.value))
        if world is None:
            raise SceneSettingsError(
                f"World '{change.value}' does not exist; use new_world to create one. "
                + runtime.name_hints(worlds.keys(), label="Worlds")
            )
        scene.world = world
    elif change.key == "new_world":
        if runtime.data_collection("worlds").get(str(change.value)) is not None:
            raise SceneSettingsError(f"World '{change.value}' already exists; use world to assign it")
        scene.world = runtime.new_world(str(change.value))
    elif change.key in {"world.strength", "world.color"}:
        _apply_background(scene, change)
    after = _read(scene, setting, change.key)
    return {"key": change.key, "before": before, "after": after}


def _apply_background(scene: Scene, change: SettingChange) -> None:
    world = scene.world
    if world is None:
        raise SceneSettingsError("The scene has no World; assign one with world or new_world first")
    background = _background_inputs(world)
    if change.key == "world.strength":
        if background is None:
            raise SceneSettingsError("world.strength needs a node-based World with a Background node")
        background["Strength"].default_value = float(change.value)
        return
    channels = [float(item) for item in change.value]  # type: ignore[union-attr]
    if background is not None:
        background["Color"].default_value = (*channels, 1.0)
    else:
        world.color = tuple(channels)


def execute_scene_settings(_context: Context, payload: JsonObject) -> JsonObject:
    """``bas.agent_data_changes`` 的执行器: 按序应用, 首个失败处停止。"""
    changes = normalize_settings(payload.get("settings"))
    scene, _view_layer = runtime.resolve_scene_and_view_layer()
    applied: list[JsonObject] = []
    error: str | None = None
    for change in changes:
        try:
            applied.append(_apply(scene, change))
        except SceneSettingsError as exc:
            error = f"settings['{change.key}'] failed: {exc}"
            break
    result: JsonObject = {
        "scene": scene.name,
        "applied": applied,
        "total": len(changes),
        "error": error,
        "undoable": bool(applied),
    }
    if error is not None and applied:
        result["note"] = (
            f"{len(applied)} of {len(changes)} settings were applied before the failure; they form one undo "
            "step. Fix the failing setting and send the remaining ones."
        )
    return result


def _run_operator(changes: Iterable[SettingChange]) -> JsonObject:
    # 延迟导入注册好的 operator, 避开 src.ops -> Agent tools 的注册环。
    from .....ops.agent_data_action import run_agent_data_action

    return run_agent_data_action("scene_settings", {"settings": {change.key: change.value for change in changes}})


def edit_scene_settings(args: JsonObject, _context: ToolContext) -> ToolOutcome:
    """规范化后经原生 Undo operator 应用一批场景设置。"""
    try:
        result = _run_operator(normalize_settings(args["settings"]))
    except (KeyError, RuntimeError, SceneSettingsError, TypeError, ValueError) as exc:
        return ToolOutcome.error(str(exc))
    return ToolOutcome(data=result, is_error=result.get("error") is not None)


# ---------------------------------------------------------------------- schema


def _settings_legend() -> str:
    lines = []
    for group in _GROUPS:
        keys = ", ".join(key for key, setting in SETTINGS.items() if setting.group == group)
        lines.append(f"{group}: {keys}")
    return " | ".join(lines)


_SETTINGS_PARAM = {
    "type": "object",
    "description": (
        "Setting key -> new value, applied in order. Keys by group: " + _settings_legend() + ". "
        "Values: integers / numbers / booleans as-is, enum identifiers as strings (Blender reports the "
        "valid identifiers on a wrong one), camera / world as datablock names, world.color as [r, g, b]. "
        "HDRI and other World node work belongs to edit_node_graph(kind=\"world\")."
    ),
    "minProperties": 1,
    "maxProperties": _MAX_SETTINGS,
    "additionalProperties": True,
}

SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name=GET_SCENE_SETTINGS,
        description=(
            "Read the current scene's render, sampling, frame, unit, color-management, World and camera "
            "settings in one call (engine, resolution, fps, output format and path, Cycles / EEVEE samples, "
            "frame range, units, view transform, World background, scene camera). Use it before "
            "edit_scene_settings and instead of run_python for these values."
        ),
        parameters=object_schema(),
        action=INSPECT_ACTION,
        handler=get_scene_settings,
        approval_title="Inspect scene settings",
    ),
    ToolSpec(
        name=EDIT_SCENE_SETTINGS,
        description=(
            "Change scene-level settings as one undo step: render engine, resolution, fps, output path / "
            "format, Cycles / EEVEE samples and device, frame range and current frame, units, color "
            "management, the scene World (assign, create, background color / strength) and the scene "
            "camera. On the first failing key the earlier ones stay applied and the error names the key."
        ),
        parameters=object_schema({"settings": _SETTINGS_PARAM}, required=["settings"]),
        action=SCENE_EDIT_ACTION,
        handler=edit_scene_settings,
        approval_title="Edit scene settings",
    ),
)


__all__ = [
    "GET_SCENE_SETTINGS",
    "EDIT_SCENE_SETTINGS",
    "SETTINGS",
    "SPECS",
    "SceneSettingsError",
    "Setting",
    "SettingChange",
    "execute_scene_settings",
    "normalize_settings",
    "read_scene_settings",
]
