from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterator

import bpy
from ...i18n import _T

WORLD_ENV_PREFIXES = ("W-", "SW-")

# ImGui slider 要求 |min/max| < FLT_MAX/2；Blender 未限时常为 ±FLT_MAX
_IMGUI_SLIDER_LIMIT = 1e10
_UNBOUNDED_THRESHOLD = 1e30


@dataclass(frozen=True, slots=True)
class WorldEnvSocketMetadata:
    """Static UI data for one world-environment socket.

    The socket's current value is intentionally excluded.  It is read from
    RNA while drawing so slider drags and changes made in another editor stay
    visible immediately.
    """

    name: str
    factory: bool | int | float | tuple[float, ...] | None
    is_color: bool
    is_rotation: bool
    is_int: bool
    scalar_range: tuple[float, float]
    scalar_range_is_fixed: bool
    vector_ranges: tuple[tuple[float, float], ...]
    step: float
    format: str
    angle_step: float
    angle_format: str


def is_world_env_node(node: bpy.types.Node) -> bool:
    return node.name.startswith(WORLD_ENV_PREFIXES) or node.label.startswith(WORLD_ENV_PREFIXES)


def iter_world_env_nodes(world: bpy.types.World | None) -> Iterator[bpy.types.Node]:
    if world is None or world.node_tree is None:
        return
    for node in world.node_tree.nodes:
        if is_world_env_node(node):
            yield node


def scene_has_world_env_nodes(scene: bpy.types.Scene | None = None) -> bool:
    if scene is not None:
        try:
            scene = bpy.data.scenes[scene.name]
        except (ReferenceError, KeyError):
            scene = None
    if scene is None:
        try:
            scene = bpy.context.scene
        except ReferenceError:
            return False
    if scene is None:
        return False
    try:
        world = scene.world
    except ReferenceError:
        return False
    return any(iter_world_env_nodes(world))


def iter_editable_sockets(node: bpy.types.Node) -> Iterator[bpy.types.NodeSocket]:
    for sock in node.inputs:
        if sock.links:
            continue
        if hasattr(sock, "enabled") and not sock.enabled:
            continue
        if sock.hide:
            continue
        if not hasattr(sock, "default_value"):
            continue
        yield sock


def get_group_interface_item(
    node: bpy.types.Node,
    sock: bpy.types.NodeSocket,
) -> bpy.types.NodeTreeInterfaceSocket | None:
    group_tree = getattr(node, "node_tree", None)
    if group_tree is None:
        return None
    ident = sock.identifier
    name = sock.name
    for item in group_tree.interface.items_tree:
        if getattr(item, "item_type", None) != "SOCKET":
            continue
        if getattr(item, "in_out", "INPUT") != "INPUT":
            continue
        if item.identifier == ident or item.name == name:
            return item
    return None


def get_interface_socket_type(node: bpy.types.Node, sock: bpy.types.NodeSocket) -> str | None:
    item = get_group_interface_item(node, sock)
    if item is None:
        return None
    return getattr(item, "socket_type", None)


def _socket_ui_meta(sock: bpy.types.NodeSocket) -> dict:
    try:
        return sock.id_properties_ui("default_value").as_dict()
    except (AttributeError, TypeError):
        return {}


def _is_int_socket(sock: bpy.types.NodeSocket, node: bpy.types.Node | None) -> bool:
    if sock.type == "INT":
        return True
    if node is not None:
        iface_type = get_interface_socket_type(node, sock)
        if iface_type == "NodeSocketInt":
            return True
    return False


def get_socket_float_step(
    sock: bpy.types.NodeSocket,
    node: bpy.types.Node | None = None,
    *,
    is_angle: bool = False,
) -> float:
    step = getattr(sock, "step", None)
    meta = _socket_ui_meta(sock)
    if step is None:
        step = meta.get("step")
    if step is not None:
        step = float(step)
        if step > 0:
            return step
    precision = meta.get("precision")
    if precision is not None:
        return 10 ** (-max(0, int(precision)))
    if is_angle:
        return 1.0
    if _is_int_socket(sock, node):
        return 1.0
    return 0.1


def get_socket_float_format(
    sock: bpy.types.NodeSocket,
    node: bpy.types.Node | None = None,
    *,
    is_angle: bool = False,
) -> str:
    if is_angle:
        return "%.0f°"
    meta = _socket_ui_meta(sock)
    precision = meta.get("precision")
    if precision is not None:
        p = max(0, int(precision))
        return f"%.{p}f"
    if _is_int_socket(sock, node):
        return "%.0f"
    step = get_socket_float_step(sock, node)
    if step >= 1:
        return "%.0f"
    if step >= 0.1:
        return "%.1f"
    if step >= 0.01:
        return "%.2f"
    return "%.3f"


def _finite_float(value, default: float | None = None) -> float | None:
    if value is None:
        return default
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(v):
        return default
    return v


def _is_unbounded_limit(value: float) -> bool:
    return abs(value) >= _UNBOUNDED_THRESHOLD


def _socket_current_float(sock: bpy.types.NodeSocket) -> float:
    try:
        raw = sock.default_value
        if hasattr(raw, "__len__"):
            return float(raw[0])
        return float(raw)
    except (TypeError, ValueError, IndexError):
        return 0.0


_DEFAULT_FLOAT_MIN = -10.0
_DEFAULT_FLOAT_MAX = 10.0
_DEFAULT_ROTATION_MIN = math.radians(-360.0)
_DEFAULT_ROTATION_MAX = math.radians(360.0)
_SUN_STRENGTH_LIMIT = 100.0
_SUN_STRENGTH_NAMES = frozenset(
    {
        "daylightintensity",
        "daylightstrength",
        "sunintensity",
        "sunstrength",
        "太阳强度",
        "日光强度",
    }
)


def _is_fixed_world_env_scalar_range(name: str) -> bool:
    normalized = "".join(str(name).strip().lower().split())
    return normalized in _SUN_STRENGTH_NAMES


def narrow_world_env_scalar_range(
    name: str,
    v_min: float,
    v_max: float,
) -> tuple[float, float]:
    """Apply conservative UI ranges to known HDR controls with broad defaults."""
    normalized = "".join(str(name).strip().lower().split())
    if normalized not in _SUN_STRENGTH_NAMES:
        return v_min, v_max
    narrowed_min = max(-_SUN_STRENGTH_LIMIT, v_min)
    narrowed_max = min(_SUN_STRENGTH_LIMIT, v_max)
    if narrowed_min >= narrowed_max:
        return v_min, v_max
    return narrowed_min, narrowed_max


def _interface_limits_are_degrees(item: bpy.types.NodeTreeInterfaceSocket) -> bool:
    subtype = getattr(item, "subtype", "") or ""
    return subtype in {"ANGLE", "EULER"}


def _soft_range_round_up(value: float, current_max: float) -> float:
    """interface.cc soft_range_round_up: .., 0.1, 0.2, 0.5, 1, 2, 5, 10, .."""
    newmax = 10.0 ** math.ceil(math.log10(value)) if value > 0.0 else 0.0
    if newmax * 0.2 >= current_max and newmax * 0.2 >= value:
        return newmax * 0.2
    if newmax * 0.5 >= current_max and newmax * 0.5 >= value:
        return newmax * 0.5
    return newmax


def _soft_range_round_down(value: float, current_min: float) -> float:
    """interface.cc soft_range_round_down: .., 0.1, 0.2, 0.5, 1, 2, 5, 10, .."""
    newmax = 10.0 ** math.floor(math.log10(value)) if value > 0.0 else 0.0
    if newmax * 5.0 <= current_min and newmax * 5.0 <= value:
        return newmax * 5.0
    if newmax * 2.0 <= current_min and newmax * 2.0 <= value:
        return newmax * 2.0
    return newmax


def expand_soft_range_for_value(
    v_min: float,
    v_max: float,
    value: float,
) -> tuple[float, float]:
    """Blender button_range_set_soft: adapt the soft range to the live value.

    When the current value escapes the cached soft range, the range grows to
    the enclosing 0.1/0.2/0.5/1/2/5 decade step instead of clamping the value
    on the first interaction.
    """
    softmin = float(v_min)
    softmax = float(v_max)
    current = _finite_float(value, None)
    if current is None:
        return softmin, softmax

    if current + 1e-10 < softmin:
        if current < 0.0:
            softmin = -_soft_range_round_up(-current, -softmin)
        else:
            softmin = _soft_range_round_down(current, softmin)
    if current - 1e-10 > softmax:
        if current < 0.0:
            softmax = -_soft_range_round_down(-current, -softmax)
        else:
            softmax = _soft_range_round_up(current, softmax)
    return softmin, softmax


def normalize_slider_range(
    v_min: float | None,
    v_max: float | None,
    current: float = 0.0,
    *,
    is_angle: bool = False,
) -> tuple[float, float]:
    """将 Blender 的极值/未限范围转换为 ImGui slider 可用的有限区间。"""
    _ = current
    fmin = _finite_float(v_min, None)
    fmax = _finite_float(v_max, None)

    if fmin is not None and _is_unbounded_limit(fmin):
        fmin = None
    if fmax is not None and _is_unbounded_limit(fmax):
        fmax = None

    if fmin is None:
        fmin = _DEFAULT_ROTATION_MIN if is_angle else _DEFAULT_FLOAT_MIN
    if fmax is None:
        fmax = _DEFAULT_ROTATION_MAX if is_angle else _DEFAULT_FLOAT_MAX

    if is_angle:
        # Rotation sockets often expose broad hard RNA limits. Keep the scrub
        # range Blender-like while preserving any narrower authored interval.
        fmin = max(fmin, _DEFAULT_ROTATION_MIN)
        fmax = min(fmax, _DEFAULT_ROTATION_MAX)
        if fmin >= fmax:
            fmin, fmax = _DEFAULT_ROTATION_MIN, _DEFAULT_ROTATION_MAX

    fmin = max(fmin, -_IMGUI_SLIDER_LIMIT)
    fmax = min(fmax, _IMGUI_SLIDER_LIMIT)
    if fmin >= fmax:
        fmax = fmin + 1.0
    return fmin, fmax


def _extract_axis_limit(value, axis: int) -> float | None:
    if value is None:
        return None
    if hasattr(value, "__len__") and not isinstance(value, str):
        try:
            return float(value[axis])
        except (IndexError, TypeError, ValueError):
            return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def get_socket_vector_axis_range(
    sock: bpy.types.NodeSocket,
    node: bpy.types.Node | None,
    axis: int,
    *,
    is_angle: bool = False,
) -> tuple[float, float]:
    """读取 VECTOR/ROTATION 插座某一轴的 min/max（旋转为弧度）。

    节点组 interface（subtype EULER/ANGLE）的 min/max 为角度，会转换为弧度。
  """
    v_min = None
    v_max = None
    iface_degrees = False

    if node is not None:
        item = get_group_interface_item(node, sock)
        if item is not None:
            iface_degrees = is_angle and _interface_limits_are_degrees(item)
            v_min = _extract_axis_limit(getattr(item, "min_value", None), axis)
            v_max = _extract_axis_limit(getattr(item, "max_value", None), axis)

    if v_min is None:
        v_min = _extract_axis_limit(getattr(sock, "min_value", None), axis)
    if v_max is None:
        v_max = _extract_axis_limit(getattr(sock, "max_value", None), axis)

    meta = _socket_ui_meta(sock)
    if v_min is None:
        v_min = _extract_axis_limit(meta.get("min"), axis)
    if v_max is None:
        v_max = _extract_axis_limit(meta.get("max"), axis)
    if v_min is None:
        v_min = _extract_axis_limit(getattr(sock, "soft_min", None), axis)
    if v_max is None:
        v_max = _extract_axis_limit(getattr(sock, "soft_max", None), axis)

    if iface_degrees:
        if v_min is not None:
            v_min = math.radians(v_min)
        if v_max is not None:
            v_max = math.radians(v_max)

    try:
        current = float(sock.default_value[axis])
    except (TypeError, ValueError, IndexError):
        current = 0.0

    return normalize_slider_range(v_min, v_max, current, is_angle=is_angle)


def get_socket_float_range(
    sock: bpy.types.NodeSocket,
    node: bpy.types.Node | None = None,
) -> tuple[float, float]:
    v_min = None
    v_max = None

    if node is not None:
        item = get_group_interface_item(node, sock)
        if item is not None:
            v_min = getattr(item, "min_value", None)
            v_max = getattr(item, "max_value", None)

    if v_min is None:
        v_min = getattr(sock, "min_value", None)
    if v_max is None:
        v_max = getattr(sock, "max_value", None)

    meta = _socket_ui_meta(sock)
    if v_min is None:
        v_min = meta.get("min")
    if v_max is None:
        v_max = meta.get("max")
    if v_min is None:
        v_min = getattr(sock, "soft_min", None)
    if v_max is None:
        v_max = getattr(sock, "soft_max", None)

    normalized = normalize_slider_range(v_min, v_max, _socket_current_float(sock))
    return narrow_world_env_scalar_range(sock.name, *normalized)


def clamp_float(value: float, v_min: float, v_max: float) -> float:
    return max(v_min, min(v_max, value))


def snap_socket_value(
    value: float,
    sock: bpy.types.NodeSocket,
    node: bpy.types.Node | None,
    v_min: float,
    v_max: float,
) -> float | int:
    value = clamp_float(value, v_min, v_max)
    if _is_int_socket(sock, node):
        return int(round(value))
    return value


def get_socket_factory_default(
    node: bpy.types.Node | None,
    sock: bpy.types.NodeSocket,
) -> bool | int | float | tuple[float, ...] | None:
    """读取节点组 interface 定义的出厂 default_value。"""
    if node is None:
        return None
    item = get_group_interface_item(node, sock)
    if item is None:
        return None
    raw = getattr(item, "default_value", None)
    if raw is None:
        return None
    if isinstance(raw, bool):
        return raw
    if hasattr(raw, "__len__") and not isinstance(raw, str):
        try:
            return tuple(float(x) for x in raw)
        except (TypeError, ValueError):
            return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if _is_int_socket(sock, node):
        return int(round(val))
    return val


def is_rotation_socket(sock: bpy.types.NodeSocket) -> bool:
    if sock.type == "ROTATION":
        return True
    subtype = getattr(sock, "subtype", "") or ""
    if subtype in {"ANGLE", "EULER"}:
        return True
    if sock.type == "VECTOR" and ("旋转" in sock.name or "rotation" in sock.name.lower()):
        return True
    return False


def is_color_socket(sock: bpy.types.NodeSocket, node: bpy.types.Node | None = None) -> bool:
    if node is not None:
        iface_type = get_interface_socket_type(node, sock)
        if iface_type == "NodeSocketColor":
            return True
    if sock.type in {"RGBA"}:
        return True
    if sock.type in {"VECTOR", "ROTATION", "VALUE", "INT", "BOOLEAN", "STRING", "SHADER"}:
        return False
    default = sock.default_value
    return hasattr(default, "__len__") and len(default) in (3, 4)


def snap_socket_value_fast(
    value: float,
    v_min: float,
    v_max: float,
    *,
    is_int: bool,
    step: float,
) -> float | int:
    """Clamp a value using already-resolved socket metadata."""
    value = clamp_float(value, v_min, v_max)
    if is_int:
        return int(round(value))
    # RNA step/precision describes native UI behavior and display precision;
    # it must not quantize each sample of this custom float scrub.
    _ = step
    return value


def build_world_env_socket_metadata(
    node: bpy.types.Node,
    sock: bpy.types.NodeSocket,
) -> WorldEnvSocketMetadata:
    """Resolve all metadata shared by the controls in one draw layout."""
    is_rotation = is_rotation_socket(sock)
    is_int = _is_int_socket(sock, node)
    return WorldEnvSocketMetadata(
        name=translate_socket_label(sock.name or sock.identifier),
        factory=get_socket_factory_default(node, sock),
        is_color=is_color_socket(sock, node),
        is_rotation=is_rotation,
        is_int=is_int,
        scalar_range=get_socket_float_range(node=node, sock=sock),
        scalar_range_is_fixed=_is_fixed_world_env_scalar_range(sock.name),
        vector_ranges=(
            tuple(
                get_socket_vector_axis_range(sock, node, axis, is_angle=is_rotation)
                for axis in range(3)
            )
            if sock.type in {"VECTOR", "ROTATION"}
            else ()
        ),
        step=get_socket_float_step(sock, node),
        format=get_socket_float_format(sock, node),
        angle_step=get_socket_float_step(sock, node, is_angle=True),
        angle_format=get_socket_float_format(sock, node, is_angle=True),
    )


def socket_unique_id(node: bpy.types.Node, sock: bpy.types.NodeSocket) -> str:
    return f"{node.as_pointer()}_{sock.identifier}"


_socket_label_cache: dict[tuple[object, str], str] = {}

# The bundled hdr.blend names its controls in Chinese; label them through English
# messages so every interface language gets a translation.
_BUNDLED_SOCKET_MESSAGES: dict[str, str] = {
    "天空强度": "Sky Strength",
    "日光强度": "Sun Strength",
    "着色": "Tint",
    "着色系数": "Tint Amount",
    "视角高度": "View Height",
    "背景模糊": "Background Blur",
    "环境反射替换": "Override Reflections",
    "替换反射颜色": "Reflection Color",
    "环境背景替换": "Override Background",
    "替换背景颜色": "Background Color",
}


def translate_socket_label(name: str) -> str:
    if not name:
        return name
    locale = getattr(getattr(bpy.app, "translations", None), "locale", None)
    key = (locale, name)
    cached = _socket_label_cache.get(key)
    if cached is not None:
        return cached
    translated = _T(_BUNDLED_SOCKET_MESSAGES.get(name, name))
    _socket_label_cache[key] = translated
    return translated


def reload_world_env_from_hdr_blend(scene: bpy.types.Scene | None = None) -> None:
    """从 assets/blend/hdr.blend 重新载入世界环境节点树，并尽量保留当前 HDR 贴图。"""
    from ...utils.world import (
        _HDR_BLEND_PATH,
        _HDR_ENV_TEXTURE_LABEL,
        _HDR_WORLD_NAME,
        _copy_world_node_tree,
        _ensure_scene_world,
        _find_env_tex_by_label,
    )

    if scene is not None:
        try:
            scene = bpy.data.scenes[scene.name]
        except (ReferenceError, KeyError):
            scene = None
    if scene is None:
        scene = bpy.context.scene
    if scene is None:
        raise RuntimeError("No active scene")

    world = scene.world
    if world is None:
        world = _ensure_scene_world(scene)

    current_image = None
    if world.node_tree is not None:
        env_tex = _find_env_tex_by_label(world.node_tree, _HDR_ENV_TEXTURE_LABEL)
        if env_tex is not None:
            current_image = env_tex.image

    if not _HDR_BLEND_PATH.is_file():
        raise FileNotFoundError(f"HDR world template not found: {_HDR_BLEND_PATH}")

    # 始终 append 新副本，不删除正在使用的模板 World，避免 StructRNA removed
    old_worlds = set(bpy.data.worlds)
    with bpy.data.libraries.load(_HDR_BLEND_PATH.as_posix(), link=False) as (data_from, data_to):
        if _HDR_WORLD_NAME not in data_from.worlds:
            raise RuntimeError(f"World '{_HDR_WORLD_NAME}' not found in {_HDR_BLEND_PATH.name}")
        data_to.worlds.append(_HDR_WORLD_NAME)

    new_templates = [w for w in bpy.data.worlds if w not in old_worlds]
    if not new_templates:
        raise RuntimeError(f"Failed to append world '{_HDR_WORLD_NAME}'")
    template = new_templates[-1]

    world = scene.world
    if world is None:
        world = _ensure_scene_world(scene)

    world.use_nodes = True
    _copy_world_node_tree(template, world)

    if current_image is not None:
        env_tex = _find_env_tex_by_label(world.node_tree, _HDR_ENV_TEXTURE_LABEL)
        if env_tex is not None:
            env_tex.image = current_image

    scene_worlds = {s.world for s in bpy.data.scenes if s.world is not None}
    for datablock in list(bpy.data.worlds):
        if datablock in (world, template) or datablock in scene_worlds:
            continue
        if _HDR_WORLD_NAME not in datablock.name:
            continue
        if datablock.users > 0:
            continue
        bpy.data.worlds.remove(datablock, do_unlink=True)
