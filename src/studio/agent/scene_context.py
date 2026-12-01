"""每次 run 开始时注入的"场景状态头": Blender / 文件 / 场景 / 活动对象的极简快照。

系统提示里此前没有任何当前场景状态, 模型几乎每个任务第一轮都先调
``get_objects_summary``; 一条几百字符的快照省掉这一轮, 也让"选中的对象"这类
指代可以直接理解。快照在 run 启动处采集一次 (主线程), 渲染成一条 system 消息
放在对话历史之后 (每 run 变化, 放在历史前面会让 provider 的前缀缓存失效)。

``capture_scene_snapshot`` 是唯一触碰 bpy 的函数, 只在主线程调用并在函数体内
惰性导入 (与 tools/blender_scene/runtime.py 相同约定); 其余部分不依赖 bpy。
"""

from __future__ import annotations

import platform
from collections.abc import Sequence
from dataclasses import dataclass

DEFAULT_MAX_PROMPT_CHARS = 800
# 选中对象最多列出的名字数; 其余折叠为 "+N more"。
MAX_SELECTED_NAMES = 6
_MAX_NAME_CHARS = 60

_HEADER = "# Blender session (captured when this run started)"
_FOOTER = (
    "These values can change during the run; verify with the scene tools before "
    "relying on them in a later round."
)


@dataclass(frozen=True)
class SceneSnapshot:
    """纯值快照; 所有字段都可安全跨线程传递。"""

    blender_version: str
    platform: str
    addon_version: str
    file_path: str
    file_dirty: bool
    scene_name: str
    object_count: int
    collection_count: int
    frame_current: int
    frame_start: int
    frame_end: int
    fps: float
    render_engine: str
    unit_system: str
    mode: str
    active_object: str
    active_type: str
    selected_count: int
    selected: tuple[str, ...]


def _clip_name(name: str) -> str:
    return name if len(name) <= _MAX_NAME_CHARS else name[: _MAX_NAME_CHARS - 1] + "…"


def _fps_text(fps: float) -> str:
    return str(int(fps)) if float(fps).is_integer() else f"{fps:.3f}".rstrip("0")


def _file_line(snapshot: SceneSnapshot) -> str:
    if not snapshot.file_path:
        return "- File: not saved yet (unsaved new file)"
    state = " (unsaved changes)" if snapshot.file_dirty else ""
    return f"- File: {snapshot.file_path}{state}"


def _selection_line(snapshot: SceneSnapshot) -> str:
    if snapshot.active_object:
        active = f'Active object: "{_clip_name(snapshot.active_object)}" ({snapshot.active_type}) in {snapshot.mode} mode'
    else:
        active = f"Active object: none ({snapshot.mode} mode)"
    if snapshot.selected_count <= 0:
        return f"- {active}; nothing selected"
    names = ", ".join(_clip_name(name) for name in snapshot.selected[:MAX_SELECTED_NAMES])
    more = snapshot.selected_count - min(len(snapshot.selected), MAX_SELECTED_NAMES)
    if more > 0:
        names = f"{names}, +{more} more" if names else f"{snapshot.selected_count} objects"
    return f"- {active}; {snapshot.selected_count} selected: {names}"


def render_scene_prompt(snapshot: SceneSnapshot, *, max_chars: int = DEFAULT_MAX_PROMPT_CHARS) -> str:
    """system 消息全文; 超预算时从选中列表开始省略, 头尾固定行始终保留。"""
    addon = f"; InfHeartOS {snapshot.addon_version}" if snapshot.addon_version else ""
    lines = [
        _HEADER,
        f"- Blender {snapshot.blender_version} on {snapshot.platform}{addon}",
        _file_line(snapshot),
        (
            f'- Scene "{_clip_name(snapshot.scene_name)}": {snapshot.object_count} objects, '
            f"{snapshot.collection_count} collections; frame {snapshot.frame_current} of "
            f"{snapshot.frame_start}–{snapshot.frame_end} at {_fps_text(snapshot.fps)} fps; "
            f"render engine {snapshot.render_engine}; units {snapshot.unit_system}"
        ),
        _selection_line(snapshot),
        _FOOTER,
    ]
    text = "\n".join(lines)
    if len(text) <= max_chars:
        return text
    # 选中名单是唯一可变长的部分: 先只保留计数, 再整体截断兜底。
    lines[4] = _selection_line(
        SceneSnapshot(**{**snapshot.__dict__, "selected": ()})
    )
    text = "\n".join(lines)
    return text if len(text) <= max_chars else text[: max(0, max_chars - 1)].rstrip() + "…"


def capture_scene_snapshot(addon_version: str = "") -> SceneSnapshot:
    """主线程调用: 读取当前上下文的场景状态; 没有活动场景时回退到首个场景。"""
    import bpy  # Blender 专有, 惰性

    context = bpy.context
    scene = context.scene
    view_layer = context.view_layer
    if scene is None:
        scene = bpy.data.scenes[0]
    if view_layer is None:
        view_layer = scene.view_layers[0]
    active = view_layer.objects.active
    # timer 上下文没有 context.selected_objects; 视图层的 selected 集合在任何上下文都可读。
    selected: Sequence = view_layer.objects.selected
    version = ".".join(str(part) for part in bpy.app.version[:3])
    return SceneSnapshot(
        blender_version=version,
        platform=platform.system() or "unknown",
        addon_version=addon_version,
        file_path=str(bpy.data.filepath or ""),
        file_dirty=bool(bpy.data.is_dirty),
        scene_name=str(scene.name),
        object_count=len(scene.objects),
        collection_count=len(bpy.data.collections),
        frame_current=int(scene.frame_current),
        frame_start=int(scene.frame_start),
        frame_end=int(scene.frame_end),
        fps=float(scene.render.fps) / float(scene.render.fps_base or 1.0),
        render_engine=str(scene.render.engine),
        unit_system=str(scene.unit_settings.system),
        mode=str(active.mode) if active is not None else "OBJECT",
        active_object=str(active.name) if active is not None else "",
        active_type=str(active.type) if active is not None else "",
        selected_count=len(selected),
        selected=tuple(str(obj.name) for obj in selected[:MAX_SELECTED_NAMES]),
    )


__all__ = [
    "DEFAULT_MAX_PROMPT_CHARS",
    "MAX_SELECTED_NAMES",
    "SceneSnapshot",
    "capture_scene_snapshot",
    "render_scene_prompt",
]
