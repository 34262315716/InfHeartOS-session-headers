"""blend 文件摘要工具 (blender.inspect): 数据块计数、缺失文件、链接库、路径信息、用途推断。

全部只读、不需要窗口, 后台模式也可用。ID 集合经 runtime.iter_id_collections
(RNA 属性表) 枚举; 4.2 与 5.x 之间有差异的 API (file_path_foreach 仅 5.0+、
sequence_editor.strips) 用 try/except AttributeError 探测后回退。

用途推断拆成两步: 主线程只采集 facts (纯数字/字符串), 纯函数 score_usage
在任何环境都可单测。
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from . import runtime
from .spec import (
    INSPECT_ACTION,
    ToolContext,
    ToolOutcome,
    ToolSpec,
    object_schema,
)

if TYPE_CHECKING:
    from bpy.types import ID, Library, Material, Scene

_T = TypeVar("_T")

GET_DATABLOCKS = "get_blendfile_summary_datablocks"
GET_MISSING_FILES = "get_blendfile_summary_missing_files"
GET_LINKED_LIBRARIES = "get_blendfile_summary_of_linked_libraries"
GET_PATH_INFO = "get_blendfile_summary_path_info"
GET_USAGE_GUESS = "get_blendfile_summary_usage_guess"

# Blender 备份命名: <file>.blend1 ... <file>.blend32 (偏好 save_version 上限 32)。
MAX_BACKUPS = 32
MAX_AUTOSAVE_LISTED = 10
# 缺失文件列表上限。
MAX_MISSING_LISTED = 200


# ---------------------------------------------------------------------- helpers


def _library_name(item: ID) -> str | None:
    library = item.library
    return library.name if library is not None else None


def _base_library(owner: ID) -> Library | None:
    """解析 owner 的相对路径时应参照的库: 链接数据 → 所在库; Library 自身 → 其父库。"""
    if runtime.rna_identifier(owner) == "Library":
        # 已按 RNA 类型判定为 Library; stub 的 ID 基类上没有 parent。
        return owner.parent  # pyright: ignore[reportAttributeAccessIssue]
    return owner.library


def _abspath(path: str, owner: ID) -> str:
    """相对路径按拥有者所在库文件解析 (链接数据的 // 相对于库文件, 不是当前文件)。"""
    import bpy  # Blender 专有, 惰性

    return os.path.normpath(bpy.path.abspath(path, library=_base_library(owner)))


# ---------------------------------------------------------------------- datablocks


def get_blendfile_summary_datablocks(_args: dict[str, object], _context: ToolContext) -> ToolOutcome:
    import bpy  # Blender 专有, 惰性

    counts: dict[str, int] = {}
    for identifier, collection in runtime.iter_id_collections():
        count = len(collection)
        if count > 0:
            counts[identifier] = count
    scene, _view_layer = runtime.resolve_scene_and_view_layer()
    window = runtime.resolve_window()
    data: dict[str, object] = {
        "filepath": bpy.data.filepath,
        "is_saved": bool(bpy.data.filepath),
        "is_dirty": bool(bpy.data.is_dirty),
        "blender_version": bpy.app.version_string,
        "datablock_counts": counts,
        "total_datablocks": sum(counts.values()),
        "scenes": [item.name for item in bpy.data.scenes],
        "active_scene": scene.name,
        "render_engine": scene.render.engine,
        "workspaces": [item.name for item in bpy.data.workspaces],
        "active_workspace": window.workspace.name if window is not None else None,
    }
    return ToolOutcome(data=data)


# ---------------------------------------------------------------------- missing files


class _MissingCollector:
    """累计检查过的引用数、缺失总数与缺失条目 (条目上限 MAX_MISSING_LISTED, 总数照实计)。"""

    def __init__(self) -> None:
        self.checked = 0
        self.missing_total = 0
        self.missing: list[dict[str, object]] = []

    def visit(self, owner: ID, path: str, *, directory_only: bool = False) -> None:
        if not path or path.startswith("<"):
            # 空路径与 <builtin> 字体等占位符不算文件引用。
            return
        self.checked += 1
        resolved = _abspath(path, owner)
        exists = os.path.isdir(os.path.dirname(resolved)) if directory_only else os.path.exists(resolved)
        if exists:
            return
        self.missing_total += 1
        if len(self.missing) < MAX_MISSING_LISTED:
            self.missing.append(
                {
                    "id_type": runtime.rna_identifier(owner),
                    "id_name": owner.name,
                    "library": _library_name(owner),
                    "path": path,
                    "abspath": resolved,
                }
            )


def _missing_via_foreach(collector: _MissingCollector) -> bool:
    """bpy.data.file_path_foreach (Blender 5.0+) 可用时用它遍历全部文件引用; 缺失该 API 返回 False。"""
    import bpy  # Blender 专有, 惰性

    try:
        foreach = bpy.data.file_path_foreach
    except AttributeError:
        return False

    # 回调按位置收 3 个参数: (ID, 路径, 元数据); 第三个在 5.0 是 None 占位,
    # 5.2 起是 BlendDataPathMeta。返回 None 表示不改写路径。
    def visit_fn(owner: ID, path: str, *_meta: object) -> None:
        collector.visit(owner, path)
        return None

    foreach(visit_fn, flags={"SKIP_PACKED", "SKIP_WEAK_REFERENCES", "RESOLVE_TOKEN"})
    return True


_SEQUENCE_IMAGE_SOURCES: frozenset[str] = frozenset({"SEQUENCE", "TILED"})
_FILE_IMAGE_SOURCES: frozenset[str] = frozenset({"FILE", "MOVIE"}) | _SEQUENCE_IMAGE_SOURCES


def _missing_manual_walk(collector: _MissingCollector) -> None:
    """4.2 回退: 手动遍历带 filepath 的 ID 类型。"""
    import bpy  # Blender 专有, 惰性

    for image in bpy.data.images:
        if image.packed_file is not None or image.source not in _FILE_IMAGE_SOURCES:
            continue
        collector.visit(image, image.filepath, directory_only=image.source in _SEQUENCE_IMAGE_SOURCES)
    for library in bpy.data.libraries:
        collector.visit(library, library.filepath)
    for font in bpy.data.fonts:
        if font.packed_file is not None:
            continue
        collector.visit(font, font.filepath)
    for sound in bpy.data.sounds:
        if sound.packed_file is not None:
            continue
        collector.visit(sound, sound.filepath)
    for clip in bpy.data.movieclips:
        collector.visit(clip, clip.filepath, directory_only=clip.source == "SEQUENCE")
    for cache_file in bpy.data.cache_files:
        collector.visit(cache_file, cache_file.filepath)
    for volume in bpy.data.volumes:
        collector.visit(volume, volume.filepath, directory_only=volume.is_sequence)


def get_blendfile_summary_missing_files(_args: dict[str, object], _context: ToolContext) -> ToolOutcome:
    collector = _MissingCollector()
    if _missing_via_foreach(collector):
        method = "file_path_foreach"
    else:
        _missing_manual_walk(collector)
        method = "manual_walk"
    data: dict[str, object] = {
        "missing": [],
        "missing_count": collector.missing_total,
        "missing_listed": 0,
        "checked": collector.checked,
        "method": method,
    }
    _fit_missing_entries(data, collector.missing)
    text = ""
    if not collector.missing:
        text = f"All {collector.checked} referenced files were found."
    elif _as_int(data["missing_listed"]) < collector.missing_total:
        text = (
            f"Listed {data['missing_listed']} of {collector.missing_total} missing files "
            "(output budget); fix or relink these first and call again for the rest."
        )
    return ToolOutcome(text=text, data=data)


def _fit_missing_entries(data: dict[str, object], entries: list[dict[str, object]]) -> None:
    """把缺失条目装进 runtime.MAX_DATA_CHARS: 按实测平均条目长度收缩, 至少每轮减一条。

    cap_text 切字符串会把 JSON 切成非法文本, 所以像 get_objects_summary 一样先序列化
    再判断; 200 条带 abspath 的条目轻易超过 30k 字符。
    """
    listed = list(entries)
    while True:
        data["missing"] = listed
        data["missing_listed"] = len(listed)
        size = len(runtime.dumps(data))
        if size <= runtime.MAX_DATA_CHARS or not listed:
            return
        per_entry = max(1.0, size / len(listed))
        keep = min(len(listed) - 1, int(runtime.MAX_DATA_CHARS / per_entry))
        listed = listed[: max(0, keep)]


# ---------------------------------------------------------------------- linked libraries


def get_blendfile_summary_of_linked_libraries(_args: dict[str, object], _context: ToolContext) -> ToolOutcome:
    import bpy  # Blender 专有, 惰性

    counts: dict[str, int] = {}
    for identifier, collection in runtime.iter_id_collections():
        if identifier == "libraries":
            continue
        for item in collection:
            library = item.library
            if library is not None:
                counts[library.name] = counts.get(library.name, 0) + 1
    direct: list[dict[str, object]] = []
    indirect: list[dict[str, object]] = []
    for library in bpy.data.libraries:
        resolved = _abspath(library.filepath, library) if library.filepath else ""
        entry: dict[str, object] = {
            "name": library.name,
            "filepath": library.filepath,
            "abspath": resolved,
            "exists": bool(resolved) and os.path.exists(resolved),
            "linked_datablocks": counts.get(library.name, 0),
        }
        if library.parent is None:
            direct.append(entry)
        else:
            entry["parent"] = library.parent.name
            indirect.append(entry)
    data: dict[str, object] = {"direct": direct, "indirect": indirect, "total": len(direct) + len(indirect)}
    text = "" if data["total"] else "This file links no external libraries."
    return ToolOutcome(text=text, data=data)


# ---------------------------------------------------------------------- path info


def _file_entry(path: Path, now: float) -> dict[str, object]:
    stat = path.stat()
    return {
        "path": str(path),
        "size_bytes": stat.st_size,
        "modified_seconds_ago": round(max(0.0, now - stat.st_mtime), 1),
    }


def _recent_files_count(config_dir: str | None) -> int | None:
    if not config_dir:
        return None
    recent = Path(config_dir) / "recent-files.txt"
    if not recent.is_file():
        return None
    try:
        lines = recent.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None
    return sum(1 for line in lines if line.strip())


def get_blendfile_summary_path_info(_args: dict[str, object], _context: ToolContext) -> ToolOutcome:
    import bpy  # Blender 专有, 惰性

    now = time.time()
    filepath = str(bpy.data.filepath)
    data: dict[str, object] = {
        "filepath": filepath,
        "is_saved": bool(filepath),
        "is_dirty": bool(bpy.data.is_dirty),
        "file_size_bytes": None,
        "modified_seconds_ago": None,
        "backups": [],
    }
    if filepath:
        current = Path(filepath)
        if current.is_file():
            entry = _file_entry(current, now)
            data["file_size_bytes"] = entry["size_bytes"]
            data["modified_seconds_ago"] = entry["modified_seconds_ago"]
        backups: list[dict[str, object]] = []
        for index in range(1, MAX_BACKUPS + 1):
            backup = Path(f"{filepath}{index}")
            if not backup.is_file():
                break
            backups.append(_file_entry(backup, now))
        data["backups"] = backups
    temp_base = Path(str(bpy.app.tempdir).rstrip("/\\")).parent
    data["autosave_dir"] = str(temp_base)
    autosaves: list[dict[str, object]] = []
    if temp_base.is_dir():
        try:
            candidates = sorted(temp_base.glob("*_autosave.blend"), key=lambda item: item.stat().st_mtime, reverse=True)
        except OSError:
            candidates = []
        for candidate in candidates[:MAX_AUTOSAVE_LISTED]:
            try:
                autosaves.append(_file_entry(candidate, now))
            except OSError:
                continue
    data["autosave_files"] = autosaves
    data["recent_files_count"] = _recent_files_count(bpy.utils.user_resource("CONFIG"))
    text = "" if filepath else "The current file has never been saved."
    return ToolOutcome(text=text, data=data)


# ---------------------------------------------------------------------- usage guess


_DEFAULT_RENDER_PATHS: frozenset[str] = frozenset({"", "/tmp/", "/tmp\\", "//", "/tmp"})


@dataclass(frozen=True)
class _Signal:
    usage: str
    certainty: float
    description: str
    fired: Callable[[dict[str, object]], bool]


def _as_int(value: object) -> int:
    """facts / 结果表里的数值都是 int, 但容器类型是 dict[str, object]; 非数值按 0。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return int(value)


def _positive(key: str) -> Callable[[dict[str, object]], bool]:
    return lambda facts: _as_int(facts.get(key, 0)) > 0


SIGNALS: tuple[_Signal, ...] = (
    _Signal("Animation", 1.0, "actions present", _positive("actions")),
    _Signal("Animation", 1.0, "armatures present", _positive("armatures")),
    _Signal("Animation", 0.5, "objects with constraints", _positive("objects_with_constraints")),
    _Signal(
        "Rendering",
        0.5,
        "non-EEVEE render engine",
        lambda facts: not runtime.is_eevee(str(facts.get("render_engine", ""))),
    ),
    _Signal(
        "Rendering",
        0.8,
        "custom render output path",
        lambda facts: str(facts.get("render_filepath", "")) not in _DEFAULT_RENDER_PATHS,
    ),
    _Signal("Rendering", 1.0, "compositor uses Render Layers", _positive("compositor_render_layers")),
    _Signal("Scripting", 1.0, "text datablocks present", _positive("texts")),
    _Signal("Video Editing", 1.0, "sequencer strips present", _positive("sequencer_strips")),
    _Signal("Modeling", 0.8, "meshes other than the default cube", _positive("non_default_meshes")),
    _Signal("Modeling", 0.7, "meshes with extra UV maps or color attributes", _positive("meshes_with_extra_layers")),
    _Signal("Modeling", 0.7, "curves or metaballs present", lambda facts: _as_int(facts.get("curves", 0)) + _as_int(facts.get("metaballs", 0)) > 0),
    _Signal("Modeling", 0.5, "objects with modifiers", _positive("objects_with_modifiers")),
    _Signal("Grease Pencil", 1.0, "grease pencil datablocks present", _positive("grease_pencils")),
    _Signal("Geometry Nodes", 1.0, "Geometry Nodes modifiers with a node group", _positive("geometry_nodes_modifiers")),
    _Signal(
        "Compositing",
        1.0,
        "compositor node tree with more than two nodes",
        lambda facts: bool(facts.get("compositor_enabled")) and _as_int(facts.get("compositor_nodes", 0)) > 2,
    ),
    _Signal("UV Unwrapping", 1.0, "meshes with more than one UV map", _positive("meshes_with_multiple_uv_maps")),
    _Signal("UV Unwrapping", 0.7, "renamed UV maps", _positive("meshes_with_renamed_uv_maps")),
    _Signal("UV Unwrapping", 0.7, "materials with image textures", _positive("materials_with_image_textures")),
    _Signal("Motion Tracking", 1.0, "movie clips present", _positive("movieclips")),
    _Signal("Audio", 1.0, "sound datablocks present", _positive("sounds")),
    _Signal("Audio", 1.0, "speaker objects present", _positive("speakers")),
)

USAGES: tuple[str, ...] = tuple(dict.fromkeys(signal.usage for signal in SIGNALS))


def score_usage(facts: dict[str, object]) -> dict[str, dict[str, object]]:
    """纯函数: facts → {usage: {score 0..100, certainty 0..1, signals[]}}, 按 score 降序。

    score 是按 certainty 加权的命中比例; certainty 是命中信号里最高的一个
    (没有命中时为 0)。
    """
    result: dict[str, dict[str, object]] = {}
    for usage in USAGES:
        own = [signal for signal in SIGNALS if signal.usage == usage]
        total_weight = sum(signal.certainty for signal in own)
        fired = [signal for signal in own if signal.fired(facts)]
        fired_weight = sum(signal.certainty for signal in fired)
        result[usage] = {
            "score": int(round(100.0 * fired_weight / total_weight)) if total_weight else 0,
            "certainty": max((signal.certainty for signal in fired), default=0.0),
            "signals": [signal.description for signal in fired],
        }
    ordered = sorted(result.items(), key=lambda item: (-_as_int(item[1]["score"]), item[0]))
    return dict(ordered)


def _count(items: Iterable[_T], predicate: Callable[[_T], bool]) -> int:
    return sum(1 for item in items if predicate(item))


def _sequencer_strip_count(scene: Scene) -> int:
    editor = scene.sequence_editor
    if editor is None:
        return 0
    try:
        return len(editor.strips_all)  # 4.4+
    except AttributeError:
        return len(editor.sequences_all)  # pyright: ignore[reportAttributeAccessIssue]  # 4.2/4.3


def _compositor_facts(scene: Scene) -> tuple[bool, int, int]:
    """(enabled, node_count, render_layers_count); 兼容 5.0 的 compositing_node_group。"""
    try:
        tree = scene.compositing_node_group  # 5.0+
        enabled = tree is not None
    except AttributeError:
        enabled = bool(scene.use_nodes)
        tree = scene.node_tree if enabled else None  # pyright: ignore[reportAttributeAccessIssue]  # 4.x
    if tree is None:
        return enabled, 0, 0
    nodes = tree.nodes
    return enabled, len(nodes), _count(nodes, lambda node: node.type == "R_LAYERS")


def _material_has_image_texture(material: Material) -> bool:
    if not material.use_nodes or material.node_tree is None:
        return False
    # image 只在 ShaderNodeTexImage 上; 已按 node.type 判定, stub 的 Node 基类上没有。
    return any(
        node.type == "TEX_IMAGE" and node.image is not None  # pyright: ignore[reportAttributeAccessIssue]
        for node in material.node_tree.nodes
    )


def collect_usage_facts() -> dict[str, object]:
    """主线程调用: 采集 score_usage 需要的全部事实。"""
    import bpy  # Blender 专有, 惰性

    counts = {identifier: len(collection) for identifier, collection in runtime.iter_id_collections()}
    scene, _view_layer = runtime.resolve_scene_and_view_layer()
    compositor_enabled, compositor_nodes, render_layers = _compositor_facts(scene)
    meshes = list(bpy.data.meshes)
    facts: dict[str, object] = {
        "actions": counts.get("actions", 0),
        "armatures": counts.get("armatures", 0),
        "texts": counts.get("texts", 0),
        "curves": counts.get("curves", 0) + counts.get("hair_curves", 0),
        "metaballs": counts.get("metaballs", 0),
        "grease_pencils": counts.get("grease_pencils", 0) + counts.get("grease_pencils_v3", 0),
        "movieclips": counts.get("movieclips", 0),
        "sounds": counts.get("sounds", 0),
        "speakers": _count(bpy.data.objects, lambda obj: obj.type == "SPEAKER"),
        "objects_with_constraints": _count(bpy.data.objects, lambda obj: len(obj.constraints) > 0),
        "objects_with_modifiers": _count(bpy.data.objects, lambda obj: len(obj.modifiers) > 0),
        "geometry_nodes_modifiers": sum(
            1
            for obj in bpy.data.objects
            for modifier in obj.modifiers
            if modifier.type == "NODES" and modifier.node_group is not None  # pyright: ignore[reportAttributeAccessIssue]
        ),
        "render_engine": scene.render.engine,
        "render_filepath": scene.render.filepath,
        "compositor_enabled": compositor_enabled,
        "compositor_nodes": compositor_nodes,
        "compositor_render_layers": render_layers,
        "sequencer_strips": sum(_sequencer_strip_count(item) for item in bpy.data.scenes),
        "non_default_meshes": _count(meshes, lambda mesh: mesh.name != "Cube" or len(mesh.vertices) != 8),
        "meshes_with_extra_layers": _count(
            meshes,
            lambda mesh: len(mesh.uv_layers) > 1 or len(mesh.color_attributes) > 0,
        ),
        "meshes_with_multiple_uv_maps": _count(meshes, lambda mesh: len(mesh.uv_layers) > 1),
        "meshes_with_renamed_uv_maps": _count(
            meshes,
            lambda mesh: any(layer.name != "UVMap" for layer in mesh.uv_layers),
        ),
        "materials_with_image_textures": _count(bpy.data.materials, _material_has_image_texture),
    }
    return facts


def get_blendfile_summary_usage_guess(_args: dict[str, object], _context: ToolContext) -> ToolOutcome:
    facts = collect_usage_facts()
    guesses = score_usage(facts)
    top = [usage for usage, info in guesses.items() if _as_int(info["score"]) > 0][:3]
    text = (
        "Most likely uses: " + ", ".join(top) + "."
        if top
        else "No usage signals found (looks like an untouched default file)."
    )
    return ToolOutcome(text=text, data={"guesses": guesses, "facts": facts})


# ---------------------------------------------------------------------- 工具表


SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name=GET_DATABLOCKS,
        description=(
            "Count every datablock type in the open .blend (meshes, materials, images, "
            "node groups, actions, ...), and report file path, saved/dirty state, Blender "
            "version, scenes with the active one and its render engine, and workspaces. "
            "Read-only; works in background mode. Good first call to size up an unfamiliar "
            "file."
        ),
        parameters=object_schema(),
        action=INSPECT_ACTION,
        handler=get_blendfile_summary_datablocks,
        approval_title="Summarize datablocks",
    ),
    ToolSpec(
        name=GET_MISSING_FILES,
        description=(
            "List external files referenced by the open .blend that do not exist on disk "
            "(images, libraries, fonts, sounds, movie clips, caches, volumes), with owning "
            "datablock, raw and absolute paths. Packed data is skipped. Read-only."
        ),
        parameters=object_schema(),
        action=INSPECT_ACTION,
        handler=get_blendfile_summary_missing_files,
        approval_title="Find missing files",
    ),
    ToolSpec(
        name=GET_LINKED_LIBRARIES,
        description=(
            "List linked library .blend files: direct and indirect (with parent), their "
            "paths, whether they exist, and how many datablocks each one provides. "
            "Read-only."
        ),
        parameters=object_schema(),
        action=INSPECT_ACTION,
        handler=get_blendfile_summary_of_linked_libraries,
        approval_title="Summarize linked libraries",
    ),
    ToolSpec(
        name=GET_PATH_INFO,
        description=(
            "Report where the open .blend lives: path, saved/dirty flags, size and age, "
            "numbered backups (.blend1, .blend2, ...), the autosave directory with recent "
            "autosave files, and how many entries the recent-files list has. Read-only."
        ),
        parameters=object_schema(),
        action=INSPECT_ACTION,
        handler=get_blendfile_summary_path_info,
        approval_title="Summarize file paths",
    ),
    ToolSpec(
        name=GET_USAGE_GUESS,
        description=(
            "Guess what the open .blend is used for (Animation, Rendering, Scripting, "
            "Video Editing, Modeling, Grease Pencil, Geometry Nodes, Compositing, UV "
            "Unwrapping, Motion Tracking, Audio) from heuristics over its content. Each "
            "guess has a 0-100 score, a certainty and the evidence that fired; the raw "
            "facts are included. Read-only."
        ),
        parameters=object_schema(),
        action=INSPECT_ACTION,
        handler=get_blendfile_summary_usage_guess,
        approval_title="Guess file usage",
    ),
)


__all__ = [
    "GET_DATABLOCKS",
    "GET_LINKED_LIBRARIES",
    "GET_MISSING_FILES",
    "GET_PATH_INFO",
    "GET_USAGE_GUESS",
    "MAX_BACKUPS",
    "SIGNALS",
    "SPECS",
    "USAGES",
    "collect_usage_facts",
    "score_usage",
]
