"""Viewport marks for scene tools: what the Agent looked at, read, edited or framed.

Runs on Blender's main thread around each scene tool's handler and publishes
marks to the shared presence bus (``agent/visibility/presence.py``). It reads the
window layout, object names, the selection and the view; it never reads scene
contents for the marks and never changes Blender data itself, except when the
user asks to restore a view a navigation tool replaced.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ...visibility.presence import PRESENCE
from .capture_tools import pick_area
from .json_types import JsonValue
from .spec import ToolOutcome

if TYPE_CHECKING:
    from bpy.types import Area, Window


_OBSERVE_TOOLS = frozenset({
    "get_screenshot_of_window_as_image", "get_screenshot_of_area_as_image",
    "get_clean_view3d_as_image", "get_screenshot_of_window_as_json",
})
# Reads that name exactly one object.
_READ_FIELDS = {"get_object_detail_summary": "name", "get_animation_summary": "object", "get_keyframes": "object"}
_SCENE_READS = frozenset({"get_objects_summary", "search_scene_entities", "get_scene_entity_relations",
                          "get_node_graph", "get_scene_settings", "inspect_scene_refinement_slots",
                          "preview_scene_changes", "verify_scene_contract"})
_EDIT_TOOLS = frozenset({"apply_scene_changes", "edit_scene_data", "edit_mesh_objects", "edit_node_graph",
                         "edit_scene_settings", "edit_keyframes", "create_scene_from_reference"})
_FRAME_TOOLS = frozenset({"jump_to_view3d_object_by_name", "jump_to_view3d_object_data_by_name"})
_WORKSPACE_TOOLS = frozenset({"jump_to_tab_by_name", "jump_to_tab_by_space_type"})
_MAX_NAMES = 16
_MAX_RESTORES = 8


@dataclass(frozen=True)
class ViewState:
    area_key: int
    location: tuple[float, float, float]
    rotation: tuple[float, float, float, float]
    distance: float
    perspective: str


@dataclass(frozen=True)
class Restore:
    """What a navigation tool replaced: the view, the selection and the workspace."""

    window_key: int
    workspace: str
    views: tuple[ViewState, ...] = ()
    selected: tuple[str, ...] = ()
    active: str = ""
    selection_changed: bool = False


_RESTORES: OrderedDict[int, Restore] = OrderedDict()
_next_restore = 1


def _window(window: Window | None) -> Window | None:
    import bpy  # Blender-only; the tool registry also loads outside Blender.

    if window is not None:
        return window
    try:
        return bpy.context.window or next(iter(bpy.context.window_manager.windows), None)
    except (AttributeError, ReferenceError, RuntimeError):
        return None


def _key(value: Area | Window | None) -> int:
    try:
        return value.as_pointer() if value is not None else 0
    except (ReferenceError, RuntimeError):
        return 0


def _object_name(values: Mapping[str, JsonValue], field: str) -> str:
    import bpy  # Blender-only; the tool registry also loads outside Blender.

    name = values.get(field)
    return name if isinstance(name, str) and name in bpy.data.objects else ""


def _changed_names(outcome: ToolOutcome | None) -> tuple[str, ...]:
    """Objects an edit reports as changed or created, bounded."""
    import bpy  # Blender-only; the tool registry also loads outside Blender.

    data = outcome.data if outcome is not None and not outcome.is_error else None
    if not isinstance(data, Mapping):
        return ()
    names: list[str] = []
    for field in ("changed", "created", "objects"):
        entries = data.get(field)
        if not isinstance(entries, (list, tuple)):
            continue
        for entry in entries[:_MAX_NAMES]:
            name = entry.get("name") if isinstance(entry, Mapping) else entry
            if isinstance(name, str) and name in bpy.data.objects and name not in names:
                names.append(name)
    return tuple(names[:_MAX_NAMES])


def _capture_restore(window: Window) -> int:
    """Remember the view, selection and workspace before a navigation tool runs."""
    global _next_restore
    views = []
    for area in window.screen.areas:
        if area.type != "VIEW_3D":
            continue
        region_3d = area.spaces.active.region_3d
        if region_3d is None:
            continue
        views.append(ViewState(_key(area), tuple(region_3d.view_location), tuple(region_3d.view_rotation),
                               float(region_3d.view_distance), str(region_3d.view_perspective)))
    view_layer = window.view_layer
    selected = tuple(obj.name for obj in view_layer.objects if obj.select_get(view_layer=view_layer))[:256]
    active = view_layer.objects.active.name if view_layer.objects.active is not None else ""
    restore_id = _next_restore
    _next_restore += 1
    _RESTORES[restore_id] = Restore(_key(window), window.workspace.name if window.workspace else "",
                                    tuple(views), selected, active)
    while len(_RESTORES) > _MAX_RESTORES:
        _RESTORES.popitem(last=False)
    return restore_id


def begin(session_id: str, tool_name: str, values: Mapping[str, JsonValue], window: Window | None) -> int:
    """Publish the mark for a scene tool about to run; returns its id (0 for none)."""
    try:
        if tool_name in _OBSERVE_TOOLS:
            target = _window(window)
            if target is None:
                return 0
            area = None
            if tool_name == "get_screenshot_of_area_as_image":
                import bpy  # Blender-only; the tool registry also loads outside Blender.

                area = pick_area(target, str(values.get("area_ui_type", "")), bpy.context.area)
            elif tool_name == "get_clean_view3d_as_image":
                import bpy  # Blender-only; the tool registry also loads outside Blender.

                area = pick_area(target, "VIEW_3D", bpy.context.area)
            return PRESENCE.begin("observe", session_id, area_type=str(area.ui_type) if area is not None else "",
                                  area_key=_key(area), window_key=_key(target))
        if tool_name in _READ_FIELDS:
            name = _object_name(values, _READ_FIELDS[tool_name])
            return PRESENCE.begin("inspect", session_id, objects=(name,) if name else ())
        if tool_name in _SCENE_READS:
            return PRESENCE.begin("inspect", session_id)
        if tool_name in _EDIT_TOOLS:
            return PRESENCE.begin("edit", session_id)
        if tool_name in _FRAME_TOOLS or tool_name in _WORKSPACE_TOOLS:
            target = _window(window)
            if target is None:
                return 0
            name = _object_name(values, "name") if tool_name == "jump_to_view3d_object_by_name" else ""
            return PRESENCE.begin("organize", session_id, objects=(name,) if name else (),
                                  window_key=_key(target), restore_id=_capture_restore(target))
    except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
        return 0
    return 0


def end(mark_id: int, tool_name: str, outcome: ToolOutcome | None) -> None:
    """Finish a scene tool's mark with what it actually changed."""
    if not mark_id:
        return
    ok = outcome is not None and not outcome.is_error
    if tool_name in _EDIT_TOOLS:
        try:
            names = _changed_names(outcome)
        except (AttributeError, ReferenceError, RuntimeError):
            names = ()
        PRESENCE.end(mark_id, ok=ok, objects=names, count=len(names))
        return
    if tool_name in _FRAME_TOOLS or tool_name in _WORKSPACE_TOOLS:
        mark = PRESENCE.get(mark_id)
        restore = _RESTORES.get(mark.restore_id) if mark is not None else None
        if restore is not None and ok:
            _mark_selection_change(mark.restore_id, restore)
        if not ok or restore is None:
            PRESENCE.dismiss(mark_id)
            return
    if tool_name == "get_objects_summary" and ok and isinstance(outcome.data, Mapping):
        objects = outcome.data.get("objects")
        PRESENCE.end(mark_id, ok=ok, count=len(objects) if isinstance(objects, (list, tuple)) else 0)
        return
    PRESENCE.end(mark_id, ok=ok)


def _mark_selection_change(restore_id: int, restore: Restore) -> None:
    import bpy  # Blender-only; the tool registry also loads outside Blender.

    window = next((item for item in bpy.context.window_manager.windows if _key(item) == restore.window_key), None)
    if window is None:
        return
    view_layer = window.view_layer
    selected = tuple(obj.name for obj in view_layer.objects if obj.select_get(view_layer=view_layer))[:256]
    _RESTORES[restore_id] = Restore(restore.window_key, restore.workspace, restore.views, restore.selected,
                                    restore.active, selected != restore.selected)


def restore_info(restore_id: int) -> Restore | None:
    return _RESTORES.get(restore_id)


def restore(restore_id: int, *, view: bool = True, selection: bool = True) -> bool:
    """Main thread: put back what a navigation tool replaced. Returns whether anything changed."""
    import bpy  # Blender-only; the tool registry also loads outside Blender.

    saved = _RESTORES.get(restore_id)
    if saved is None:
        return False
    window = next((item for item in bpy.context.window_manager.windows if _key(item) == saved.window_key), None)
    if window is None:
        return False
    changed = False
    if view:
        if saved.workspace and window.workspace.name != saved.workspace and saved.workspace in bpy.data.workspaces:
            window.workspace = bpy.data.workspaces[saved.workspace]
            changed = True
        for state in saved.views:
            area = next((item for item in window.screen.areas if _key(item) == state.area_key), None)
            region_3d = area.spaces.active.region_3d if area is not None and area.type == "VIEW_3D" else None
            if region_3d is None:
                continue
            region_3d.view_location = state.location
            region_3d.view_rotation = state.rotation
            region_3d.view_distance = state.distance
            region_3d.view_perspective = state.perspective
            area.tag_redraw()
            changed = True
    if selection and saved.selection_changed:
        view_layer = window.view_layer
        keep = set(saved.selected)
        for obj in view_layer.objects:
            obj.select_set(obj.name in keep, view_layer=view_layer)
        active = view_layer.objects.get(saved.active) if saved.active else None
        view_layer.objects.active = active
        changed = True
    if changed:
        _RESTORES.pop(restore_id, None)
    return changed
