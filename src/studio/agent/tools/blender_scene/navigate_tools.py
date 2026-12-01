"""导航工具 (blender.navigate): 切换工作区、按编辑器类型切换、在 3D 视口取景对象。

全部需要交互窗口 (requires_window; Provider 预检后经 ToolContext.window 传入)。
它们改的是 UI 状态 (工作区、选择、模式、视图), 不改场景数据; 只有
allow_edits=True 时才会为"揭示"对象而修改可见性标志 / 解除集合排除, 或为缺失
的编辑器新建工作区。

两个 jump_to_view3d_* 工具共用 _focus_object, 不复制。
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from . import runtime
from .spec import (
    NAVIGATE_ACTION,
    ToolContext,
    ToolOutcome,
    ToolSpec,
    boolean_param,
    object_schema,
    string_param,
)

if TYPE_CHECKING:
    from bpy.types import Area, LayerCollection, Object, Screen, ViewLayer, Window

JUMP_TO_TAB_BY_NAME = "jump_to_tab_by_name"
JUMP_TO_TAB_BY_SPACE_TYPE = "jump_to_tab_by_space_type"
JUMP_TO_VIEW3D_OBJECT = "jump_to_view3d_object_by_name"
JUMP_TO_VIEW3D_OBJECT_DATA = "jump_to_view3d_object_data_by_name"

# Area.type 枚举 (rna_enum_space_type_items, 2.8 起稳定)。不含 EMPTY, 也不含
# TOPBAR / STATUSBAR: 它们是 global area, 不在 screen.areas 里, 也不能赋给 Area.type。
SPACE_TYPES: tuple[str, ...] = (
    "VIEW_3D",
    "IMAGE_EDITOR",
    "NODE_EDITOR",
    "SEQUENCE_EDITOR",
    "CLIP_EDITOR",
    "DOPESHEET_EDITOR",
    "GRAPH_EDITOR",
    "NLA_EDITOR",
    "TEXT_EDITOR",
    "CONSOLE",
    "INFO",
    "OUTLINER",
    "PROPERTIES",
    "FILE_BROWSER",
    "SPREADSHEET",
    "PREFERENCES",
)


# ---------------------------------------------------------------------- 工作区


def jump_to_tab_by_name(args: dict[str, object], context: ToolContext) -> ToolOutcome:
    import bpy  # Blender 专有, 惰性

    window = context.require_window()
    name = str(args["name"])
    # 按名查找用 in + []: bpy_prop_collection.get 在 stub 里返回类型退化为 None。
    if name not in bpy.data.workspaces:
        return ToolOutcome.error(
            f"Workspace '{name}' not found. "
            + runtime.name_hints(bpy.data.workspaces.keys(), label="Available workspaces")
        )
    workspace = bpy.data.workspaces[name]
    previous = window.workspace.name
    if previous == workspace.name:
        return ToolOutcome(
            text=f"Workspace '{name}' is already active.",
            data={"workspace": workspace.name, "previous_workspace": previous, "changed": False},
        )
    window.workspace = workspace
    return ToolOutcome(
        data={"workspace": workspace.name, "previous_workspace": previous, "changed": True}
    )


def _largest_area(screen: Screen) -> Area | None:
    largest: Area | None = None
    largest_size = -1
    for area in screen.areas:
        size = int(area.width) * int(area.height)
        if size > largest_size:
            largest, largest_size = area, size
    return largest


def jump_to_tab_by_space_type(args: dict[str, object], context: ToolContext) -> ToolOutcome:
    import bpy  # Blender 专有, 惰性

    window = context.require_window()
    space_type = str(args["space_type"])
    allow_edits = bool(args["allow_edits"])
    previous = window.workspace.name

    current_largest = _largest_area(window.screen)
    if current_largest is not None and current_largest.type == space_type:
        return ToolOutcome(
            text=f"The active workspace '{previous}' already shows a {space_type} editor.",
            data={
                "workspace": previous,
                "space_type": space_type,
                "created": False,
                "changed": False,
                "previous_workspace": previous,
            },
        )

    available: set[str] = set()
    for workspace in bpy.data.workspaces:
        for screen in workspace.screens:
            largest = _largest_area(screen)
            if largest is None:
                continue
            available.add(str(largest.type))
            if largest.type == space_type:
                window.workspace = workspace
                return ToolOutcome(
                    data={
                        "workspace": workspace.name,
                        "space_type": space_type,
                        "created": False,
                        "changed": True,
                        "previous_workspace": previous,
                    }
                )

    if not allow_edits:
        return ToolOutcome.error(
            f"No workspace has a {space_type} editor as its main area. "
            + runtime.name_hints(available, label="Available space types")
            + ". Call again with allow_edits=true to create one."
        )

    try:
        with bpy.context.temp_override(window=window):
            bpy.ops.workspace.duplicate()
    except RuntimeError as exc:
        return ToolOutcome.error(f"Could not duplicate the active workspace: {exc}")
    created = window.workspace
    created.name = space_type.replace("_", " ").title()
    largest = _largest_area(window.screen)
    if largest is None:
        return ToolOutcome.error("Duplicated workspace has no areas to change.")
    try:
        with bpy.context.temp_override(window=window, area=largest):
            # space_type 已由 schema 枚举限定在 SPACE_TYPES 内; stub 里 Area.type 是 Literal。
            largest.type = space_type  # pyright: ignore[reportAttributeAccessIssue]
    except RuntimeError as exc:
        return ToolOutcome.error(f"Created workspace '{created.name}' but could not switch its main area: {exc}")
    return ToolOutcome(
        data={
            "workspace": created.name,
            "space_type": space_type,
            "created": True,
            "changed": True,
            "previous_workspace": previous,
        }
    )


# ---------------------------------------------------------------------- 3D 视口取景


def _reveal_layers(layer: LayerCollection, obj: Object, revealed: list[str]) -> bool:
    """递归解除包含 obj 的每一级 LayerCollection 的排除/隐藏; 返回该子树是否包含 obj。"""
    contains = obj.name in layer.collection.objects
    for child in layer.children:
        if _reveal_layers(child, obj, revealed):
            contains = True
    if not contains:
        return False
    changed = False
    if layer.exclude:
        layer.exclude = False
        changed = True
    if layer.hide_viewport:
        layer.hide_viewport = False
        changed = True
    if layer.collection.hide_viewport:
        layer.collection.hide_viewport = False
        changed = True
    if changed:
        revealed.append(layer.collection.name)
    return True


def _focus_object(obj: Object, *, allow_edits: bool, window: Window, view_layer: ViewLayer) -> ToolOutcome:
    import bpy  # Blender 专有, 惰性

    revealed_object = False
    revealed_collections: list[str] = []
    if allow_edits:
        if obj.hide_viewport:
            obj.hide_viewport = False
            revealed_object = True
        _reveal_layers(view_layer.layer_collection, obj, revealed_collections)

    if obj.name not in view_layer.objects:
        hint = (
            " Call again with allow_edits=true to enable its collection."
            if not allow_edits
            else ""
        )
        return ToolOutcome.error(
            f"Object '{obj.name}' is not in the active view layer '{view_layer.name}' "
            f"(its collection is excluded or it belongs to another scene).{hint}"
        )
    if allow_edits and obj.hide_get(view_layer=view_layer):
        obj.hide_set(False, view_layer=view_layer)
        revealed_object = True

    previous_mode = str(bpy.context.mode)
    if previous_mode != "OBJECT":
        try:
            with bpy.context.temp_override(window=window):
                bpy.ops.object.mode_set(mode="OBJECT")
        except RuntimeError as exc:
            return ToolOutcome.error(f"Could not leave {previous_mode} mode: {exc}")

    for other in view_layer.objects:
        if other.select_get(view_layer=view_layer):
            other.select_set(False, view_layer=view_layer)
    obj.select_set(True, view_layer=view_layer)
    view_layer.objects.active = obj

    framed = False
    frame_error = ""
    for area in window.screen.areas:
        if area.type != "VIEW_3D":
            continue
        space = area.spaces.active
        if space is None:
            continue
        # area.type == "VIEW_3D" 保证 space 是 SpaceView3D; stub 无法据此收窄。
        region_3d = space.region_3d  # pyright: ignore[reportAttributeAccessIssue]
        if region_3d is not None and region_3d.view_perspective == "CAMERA":
            region_3d.view_perspective = "PERSP"
        region = None
        for candidate in area.regions:
            if candidate.type == "WINDOW":
                region = candidate
                break
        try:
            with bpy.context.temp_override(window=window, area=area, region=region):
                bpy.ops.view3d.view_selected()
            framed = True
        except RuntimeError as exc:
            frame_error = str(exc)
        break

    data: dict[str, object] = {
        "object": obj.name,
        "type": obj.type,
        "location": runtime.floats(obj.location),
        "framed": framed,
        "revealed": {"object": revealed_object, "collections": revealed_collections},
    }
    if previous_mode != "OBJECT":
        data["mode_switched_from"] = previous_mode
    text = ""
    if not framed:
        text = (
            f"Object selected and made active, but not framed: {frame_error}"
            if frame_error
            else "Object selected and made active, but no 3D viewport is open in the active screen to frame it."
        )
    return ToolOutcome(text=text, data=data)


def jump_to_view3d_object_by_name(args: dict[str, object], context: ToolContext) -> ToolOutcome:
    import bpy  # Blender 专有, 惰性

    window = context.require_window()
    name = str(args["name"])
    if name not in bpy.data.objects:
        return ToolOutcome.error(
            f"Object '{name}' not found. "
            + runtime.name_hints(bpy.data.objects.keys(), label="Objects")
        )
    obj = bpy.data.objects[name]
    _scene, view_layer = runtime.resolve_scene_and_view_layer()
    return _focus_object(obj, allow_edits=bool(args["allow_edits"]), window=window, view_layer=view_layer)


def jump_to_view3d_object_data_by_name(args: dict[str, object], context: ToolContext) -> ToolOutcome:
    import bpy  # Blender 专有, 惰性

    window = context.require_window()
    name = str(args["name"])
    _scene, view_layer = runtime.resolve_scene_and_view_layer()
    users = [obj for obj in bpy.data.objects if obj.data is not None and obj.data.name == name]
    if not users:
        data_names = {obj.data.name for obj in bpy.data.objects if obj.data is not None}
        return ToolOutcome.error(
            f"No object uses a data block named '{name}'. "
            + runtime.name_hints(data_names, label="Object data names")
        )
    # 多用户时优先取当前视图层里的那个。
    target = users[0]
    for candidate in users:
        if candidate.name in view_layer.objects:
            target = candidate
            break
    outcome = _focus_object(target, allow_edits=bool(args["allow_edits"]), window=window, view_layer=view_layer)
    if outcome.is_error or outcome.data is None:
        return outcome
    data = dict(outcome.data)
    data["data_name"] = name
    data["other_users"] = len(users) - 1
    return ToolOutcome(text=outcome.text, data=data)


# ---------------------------------------------------------------------- 工具表


_ALLOW_EDITS_REVEAL = boolean_param(
    "Also reveal the object if needed: clear its hide flags and un-exclude / unhide "
    "every collection that contains it in the active view layer. Default false.",
    default=False,
)

SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name=JUMP_TO_TAB_BY_NAME,
        description=(
            "Switch the active Blender window to the workspace tab with the given exact "
            "name (e.g. Layout, Modeling, Sculpting, UV Editing, Texture Paint, Shading, "
            "Animation, Rendering, Compositing, Geometry Nodes, Scripting). Unknown names "
            "get the list of available workspaces. Needs an interactive window."
        ),
        parameters=object_schema(
            {"name": string_param("Exact workspace name; see get_screenshot_of_window_as_json.")},
            required=["name"],
        ),
        action=NAVIGATE_ACTION,
        handler=jump_to_tab_by_name,
        requires_window=True,
        approval_title="Switch workspace",
    ),
    ToolSpec(
        name=JUMP_TO_TAB_BY_SPACE_TYPE,
        description=(
            "Switch to the first workspace whose main (largest) area is the given editor "
            "type (Area.type, e.g. VIEW_3D, NODE_EDITOR, TEXT_EDITOR, IMAGE_EDITOR, "
            "SPREADSHEET). Stays put if the active workspace already shows it. If none "
            "exists and allow_edits is true, duplicates the active workspace, names it "
            "after the editor and converts its main area. Needs an interactive window."
        ),
        parameters=object_schema(
            {
                "space_type": string_param("Editor type of the main area.", enum=SPACE_TYPES),
                "allow_edits": boolean_param(
                    "Create a new workspace when no existing one matches. Default false.",
                    default=False,
                ),
            },
            required=["space_type"],
        ),
        action=NAVIGATE_ACTION,
        handler=jump_to_tab_by_space_type,
        requires_window=True,
        approval_title="Switch to editor type",
    ),
    ToolSpec(
        name=JUMP_TO_VIEW3D_OBJECT,
        description=(
            "Select an object by exact name, make it active, leave edit/sculpt modes for "
            "Object mode, and frame it in the first 3D viewport of the active screen "
            "(switching a camera view to perspective). Objects hidden or in excluded "
            "collections are only revealed when allow_edits is true; otherwise the error "
            "explains why. Needs an interactive window."
        ),
        parameters=object_schema(
            {
                "name": string_param("Exact object name."),
                "allow_edits": _ALLOW_EDITS_REVEAL,
            },
            required=["name"],
        ),
        action=NAVIGATE_ACTION,
        handler=jump_to_view3d_object_by_name,
        requires_window=True,
        approval_title="Focus object in 3D viewport",
    ),
    ToolSpec(
        name=JUMP_TO_VIEW3D_OBJECT_DATA,
        description=(
            "Like jump_to_view3d_object_by_name, but finds the object by the name of its "
            "data block (mesh, curve, camera data, ...). When several objects share the "
            "data, prefers one in the active view layer and reports other_users. Needs an "
            "interactive window."
        ),
        parameters=object_schema(
            {
                "name": string_param("Exact object data (mesh/curve/...) name."),
                "allow_edits": _ALLOW_EDITS_REVEAL,
            },
            required=["name"],
        ),
        action=NAVIGATE_ACTION,
        handler=jump_to_view3d_object_data_by_name,
        requires_window=True,
        approval_title="Focus object data in 3D viewport",
    ),
)


__all__ = [
    "JUMP_TO_TAB_BY_NAME",
    "JUMP_TO_TAB_BY_SPACE_TYPE",
    "JUMP_TO_VIEW3D_OBJECT",
    "JUMP_TO_VIEW3D_OBJECT_DATA",
    "SPACE_TYPES",
    "SPECS",
    "jump_to_tab_by_name",
    "jump_to_tab_by_space_type",
    "jump_to_view3d_object_by_name",
    "jump_to_view3d_object_data_by_name",
]
