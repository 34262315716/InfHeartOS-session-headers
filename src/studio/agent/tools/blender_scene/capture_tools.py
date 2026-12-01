"""截图工具 (blender.inspect): 整窗口截图、单区域截图, 结果内联为图片。

两个 handler 都需要交互窗口 (requires_window; Provider 预检后经
ToolContext.window 传入), 在主线程用 temp_override 给 screen.screenshot /
screen.screenshot_area 补上下文, 再经 runtime.pack_image 缩到模型可用体积。
临时目录随 with 块删除。

area_ui_type 不在 schema 里写死枚举: Area.ui_type 的取值随 Blender 版本变化
(节点树类型、编辑器子模式), 运行时按当前屏幕实际存在的 ui_type 校验并在
不命中时列出可用值。
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from . import runtime
from .json_types import JsonObject
from .spec import (
    INSPECT_ACTION,
    ToolContext,
    ToolOutcome,
    ToolSpec,
    int_arg,
    integer_param,
    object_schema,
    string_param,
)

if TYPE_CHECKING:
    from bpy.types import Area, Region, Window

GET_WINDOW_SCREENSHOT = "get_screenshot_of_window_as_image"
GET_AREA_SCREENSHOT = "get_screenshot_of_area_as_image"
GET_CLEAN_VIEW3D = "get_clean_view3d_as_image"

_SIZE_LIMIT_DESCRIPTION = (
    "Upper bound for the returned PNG in bytes; the image is downscaled until it "
    f"fits. 0 = default ({runtime.MAX_IMAGE_BYTES}). Values below "
    f"{runtime.MIN_IMAGE_BYTES_LIMIT} are raised to that minimum."
)


def _capture(
    tool_name: str,
    file_stem: str,
    size_limit: int,
    operator_call: Callable[[str], None],
    label: str,
) -> ToolOutcome:
    """公共流程: 临时目录 → 算子写 PNG → pack_image → ToolOutcome(text, image)。"""
    import bpy  # Blender 专有, 惰性

    pixel_size = float(bpy.context.preferences.system.pixel_size)
    with tempfile.TemporaryDirectory(prefix="bas_shot_") as tmp:
        path = Path(tmp) / f"{file_stem}.png"
        try:
            operator_call(str(path))
        except RuntimeError as exc:
            return ToolOutcome.error(f"{tool_name} failed: {exc}")
        packed = runtime.pack_image(path, size_limit=size_limit, pixel_size=pixel_size)
        if isinstance(packed, str):
            return ToolOutcome.error(f"{tool_name}: {packed}")
        image, size_text = packed
    return ToolOutcome(text=f"{label}: {size_text}", images=(image,))


def get_screenshot_of_window_as_image(args: dict[str, object], context: ToolContext) -> ToolOutcome:
    import bpy  # Blender 专有, 惰性

    window = context.require_window()
    size_limit = runtime.image_size_limit(int_arg(args, "size_limit_in_bytes"))

    def capture(filepath: str) -> None:
        with bpy.context.temp_override(window=window):
            bpy.ops.screen.screenshot(filepath=filepath)

    return _capture(
        GET_WINDOW_SCREENSHOT,
        "window",
        size_limit,
        capture,
        f"Screenshot of window '{window.screen.name}' (workspace '{window.workspace.name}')",
    )


def pick_area(window: Window, ui_type: str, current_area: Area | None) -> Area | None:
    """The area a screenshot of ``ui_type`` shows: the current one, else the largest."""
    matches = [area for area in window.screen.areas if area.ui_type == ui_type]
    if not matches:
        return None
    if current_area is not None:
        for area in matches:
            if area == current_area:
                return area
    return max(matches, key=lambda area: int(area.width) * int(area.height))


def get_screenshot_of_area_as_image(args: dict[str, object], context: ToolContext) -> ToolOutcome:
    import bpy  # Blender 专有, 惰性

    window = context.require_window()
    ui_type = str(args["area_ui_type"])
    area = pick_area(window, ui_type, bpy.context.area)
    if area is None:
        available = sorted({str(item.ui_type) for item in window.screen.areas})
        return ToolOutcome.error(
            f"No area with ui_type '{ui_type}' in screen '{window.screen.name}'. "
            + runtime.name_hints(available, label="Available ui_type values")
        )
    size_limit = runtime.image_size_limit(int_arg(args, "size_limit_in_bytes"))

    def capture(filepath: str) -> None:
        with bpy.context.temp_override(window=window, area=area):
            bpy.ops.screen.screenshot_area(filepath=filepath)

    return _capture(
        GET_AREA_SCREENSHOT,
        f"area_{ui_type}",
        size_limit,
        capture,
        f"Screenshot of {ui_type} area ({int(area.width)}x{int(area.height)} px on screen "
        f"'{window.screen.name}')",
    )


def _window_region(area: Area) -> Region | None:
    return next(
        (region for region in area.regions if region.type == "WINDOW"),
        None,
    )


def _capture_clean_view3d_file(window: Window, directory: Path) -> Path:
    import bpy  # Blender host dependency, kept out of ordinary Python tests.

    # Delayed to avoid loading the GPU/local-reference runtime while the Agent
    # tool registry is imported outside Blender.
    from ....local_references.scene import capture_clean_viewport

    area = pick_area(window, "VIEW_3D", bpy.context.area)
    if area is None:
        raise RuntimeError(
            f"No VIEW_3D area is open in screen '{window.screen.name}'"
        )
    region = _window_region(area)
    if region is None:
        raise RuntimeError("The VIEW_3D area has no drawable window region")
    with bpy.context.temp_override(window=window, area=area, region=region):
        return Path(capture_clean_viewport(bpy.context, directory))


def get_clean_view3d_as_image(
    args: JsonObject,
    context: ToolContext,
) -> ToolOutcome:
    """Capture scene pixels from the current View3D without application UI."""
    window = context.require_window()
    size_limit = runtime.image_size_limit(int_arg(args, "size_limit_in_bytes"))
    with tempfile.TemporaryDirectory(prefix="bas_clean_view3d_") as tmp:
        directory = Path(tmp)
        try:
            path = _capture_clean_view3d_file(window, directory)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            return ToolOutcome.error(f"{GET_CLEAN_VIEW3D} failed: {exc}")
        packed = runtime.pack_image(
            path,
            size_limit=size_limit,
            pixel_size=1.0,
            work_dir=directory,
        )
        if isinstance(packed, str):
            return ToolOutcome.error(f"{GET_CLEAN_VIEW3D}: {packed}")
        image, size_text = packed
    return ToolOutcome(
        text=(
            f"Clean VIEW_3D evidence from screen '{window.screen.name}' "
            f"(Studio UI, overlays and gizmos excluded): {size_text}"
        ),
        images=(image,),
    )


SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name=GET_WINDOW_SCREENSHOT,
        description=(
            "Capture the whole active Blender window as a PNG image and return it inline "
            "(downscaled to fit the byte limit). Use it to see what the user sees: layout, "
            "viewport, panels, dialogs. Read-only; needs an interactive window (not "
            "available in background mode). For a single editor use "
            "get_screenshot_of_area_as_image; for machine-readable layout use "
            "get_screenshot_of_window_as_json."
        ),
        parameters=object_schema(
            {
                "size_limit_in_bytes": integer_param(
                    _SIZE_LIMIT_DESCRIPTION,
                    minimum=0,
                    maximum=runtime.MAX_IMAGE_BYTES_LIMIT,
                    default=0,
                ),
            }
        ),
        action=INSPECT_ACTION,
        handler=get_screenshot_of_window_as_image,
        requires_window=True,
        approval_title="Capture Blender window",
    ),
    ToolSpec(
        name=GET_AREA_SCREENSHOT,
        description=(
            "Capture one editor area of the active Blender window as a PNG image and return "
            "it inline (downscaled to fit the byte limit). area_ui_type is the area's "
            "`ui_type` as reported by get_screenshot_of_window_as_json, e.g. VIEW_3D, "
            "OUTLINER, PROPERTIES, IMAGE_EDITOR, ShaderNodeTree, GeometryNodeTree, "
            "TEXT_EDITOR, CONSOLE, SPREADSHEET. When several areas match, the current one "
            "or the largest is used. This captures the final displayed pixels, including "
            "Blender overlays and add-on UI. Use get_clean_view3d_as_image instead for "
            "scene-only visual evidence. Read-only; needs an interactive window."
        ),
        parameters=object_schema(
            {
                "area_ui_type": string_param(
                    "Area ui_type to capture (see get_screenshot_of_window_as_json)."
                ),
                "size_limit_in_bytes": integer_param(
                    _SIZE_LIMIT_DESCRIPTION,
                    minimum=0,
                    maximum=runtime.MAX_IMAGE_BYTES_LIMIT,
                    default=0,
                ),
            },
            required=["area_ui_type"],
        ),
        action=INSPECT_ACTION,
        handler=get_screenshot_of_area_as_image,
        requires_window=True,
        approval_title="Capture Blender editor area",
    ),
    ToolSpec(
        name=GET_CLEAN_VIEW3D,
        description=(
            "Capture the current 3D viewport scene as a PNG without InfHeartOS windows, "
            "custom POST_PIXEL UI, Blender overlays, gizmos or selection outlines. It "
            "preserves the live view, shading, projection and color management and does "
            "not change the user's scene or navigation. Use this for visual verification; "
            "use get_screenshot_of_area_as_image only when the displayed UI itself matters."
        ),
        parameters=object_schema(
            {
                "size_limit_in_bytes": integer_param(
                    _SIZE_LIMIT_DESCRIPTION,
                    minimum=0,
                    maximum=runtime.MAX_IMAGE_BYTES_LIMIT,
                    default=0,
                ),
            }
        ),
        action=INSPECT_ACTION,
        handler=get_clean_view3d_as_image,
        requires_window=True,
        approval_title="Capture clean 3D viewport",
    ),
)


__all__ = [
    "GET_AREA_SCREENSHOT",
    "GET_CLEAN_VIEW3D",
    "GET_WINDOW_SCREENSHOT",
    "get_clean_view3d_as_image",
    "SPECS",
    "get_screenshot_of_area_as_image",
    "get_screenshot_of_window_as_image",
]
