from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import bpy
from slimgui import imgui

from ..gui.app.themes import get_theme
from ..gui.app.style_scopes import push_button_primary
from ..gui.controls import (
    Drag,
    Dropdown,
    EnumTile,
    configure_expanded_enum_tile,
    drag_style,
    dropdown_style,
    enum_tile_style,
)
from ..gui.tooltip import HoverRect, draw_text_tooltip
from ..gui.widgets import CustomWidgets
from ..gui.window_bounds import get_viewport_safe_rect
from ...utils.render import (
    FRAME_RANGE_MAX_FILE_BYTES,
    FRAME_RANGE_MAX_FRAMES,
    FRAME_RANGE_MODE_FRAMES,
    FRAME_RANGE_MODE_TIME,
    FRAME_RANGE_RESOLUTIONS,
    RenderType,
    display_frame_range_for_asset,
    duration_from_frame_range,
    effective_scene_fps,
    frame_range_from_duration,
    normalize_frame_range_mode,
    normalize_frame_range_resolution,
)

# ``SegmentedControl`` / ``segmented_control_style`` remain supported by the
# shared controls module for older render-source integrations; this popup uses
# the newer EnumTile presentation for the same render-type choices.

if TYPE_CHECKING:
    from ..studio import AIStudio


Translate = Callable[[str], str]


_RENDER_PREVIEW_IMAGES = {
    RenderType.CAMERA_RENDER: "media/render_previews/concrete_cat_statue_render",
    RenderType.CAMERA_DEPTH: "media/render_previews/concrete_cat_statue_depth",
    RenderType.FAST_RENDER: "media/render_previews/concrete_cat_statue_preview",
    RenderType.WHITE_MODEL: "media/render_previews/concrete_cat_statue_white_model",
}


_RENDER_TYPE_DRAW_DATA = {
    RenderType.CAMERA_RENDER: {
        "label": "Render",
        "title": "Full Render",
        "tips": (
            "Follows renderer settings; quality and speed depend on the renderer settings.",
            "(May take a long time)",
        ),
        "width": 700,
    },
    RenderType.CAMERA_DEPTH: {
        "label": "Depth",
        "title": "Depth Render",
        "tips": (
            "Output camera depth information",
            "(Preview the result via View > Shading > Render Pass > Mist, and adjust it via World Properties > Mist Pass)",
        ),
        "width": 900,
    },
    RenderType.FAST_RENDER: {
        "label": "Preview",
        "title": "Fast Render",
        "tips": (
            "Uses Q-RENDER strategy for extremely fast rendering.",
            "(Suitable for tasks that do not require high image precision)",
        ),
        "width": 500,
    },
    RenderType.WHITE_MODEL: {
        "label": "White Model",
        "title": "White Model Render",
        "tips": (
            "Renders the active camera with a single-color Workbench material.",
            "(Materials, compositor effects, and scene lights are ignored)",
        ),
        "width": 620,
    },
}


def _render_source_popup_width(
    preferred_content_width: float,
    window_padding_x: float,
    safe_width: float,
    minimum_width: float = 480.0,
) -> float:
    """Fit the render-source popup to its labels without leaving the safe area."""

    preferred = max(1.0, float(preferred_content_width))
    padding = max(0.0, float(window_padding_x))
    minimum = max(1.0, float(minimum_width))
    available = max(1.0, float(safe_width))
    return min(max(minimum, preferred + padding * 2.0), available)


def _enum_tile_preferred_width(
    labels: tuple[str, ...],
    *,
    min_item_width: float = 44.0,
    text_padding: float = 12.0,
    container_padding: float = 12.0,
    item_spacing: float = 6.0,
) -> float:
    """Return the equal-column width needed by the expanded enum style."""

    if not labels:
        return 0.0
    item_width = max(
        max(1.0, float(min_item_width)),
        max(imgui.calc_text_size(str(label))[0] for label in labels)
        + max(0.0, float(text_padding)) * 2.0,
    )
    return (
        item_width * len(labels)
        + max(0, len(labels) - 1) * max(0.0, float(item_spacing))
        + max(0.0, float(container_padding)) * 2.0
    )


def render_source_title(asset: Any, translate: Translate) -> str:
    source = getattr(asset, "source_type", None)
    source_value = str(getattr(source, "value", ""))
    titles = {
        "camera": "Active Camera(Current Frame)",
        "frame": "Key Frame",
        "video_frame_range": "Render Frame Range",
    }
    return translate(titles.get(source_value, getattr(source, "display_name", "")))


def render_type_display_name(render_type: Any, translate: Translate) -> str:
    try:
        render_type = RenderType(render_type)
    except (TypeError, ValueError):
        pass
    data = _RENDER_TYPE_DRAW_DATA.get(render_type, {})
    label = data.get("label")
    if label:
        return translate(label)
    return str(getattr(render_type, "value", render_type) or "")


def frame_range_mode_display_name(mode: Any, translate: Translate) -> str:
    labels = {
        FRAME_RANGE_MODE_FRAMES: "By Frames",
        FRAME_RANGE_MODE_TIME: "By Time",
    }
    return translate(labels[normalize_frame_range_mode(mode)])


def render_source_tooltip_content(
    asset: Any,
    translate: Translate,
    *,
    scene: Any | None = None,
) -> tuple[str, tuple[str, ...]]:
    """Return the live parameters shown by every virtual-source hover surface."""
    if scene is None:
        scene = getattr(bpy.context, "scene", None)

    source = getattr(asset, "source_type", None)
    source_value = str(getattr(source, "value", ""))
    active_camera = getattr(scene, "camera", None)
    active_camera_name = str(getattr(active_camera, "name", "") or "").strip()
    stored_camera_name = str(getattr(asset, "camera_name", "") or "").strip()
    camera_name = (
        stored_camera_name if source_value == "video_frame_range" else active_camera_name
    )
    if not camera_name:
        camera_name = translate("No camera in the scene")

    lines: list[str] = []
    if source_value == "camera":
        current_frame = int(getattr(scene, "frame_current", 0) or 0)
        lines.append(f"{translate('Current Frame')}: {current_frame}")
    elif source_value == "frame":
        lines.append(f"{translate('Current Frame')}: {int(getattr(asset, 'frame', 0) or 0)}")
    elif source_value == "video_frame_range":
        render = getattr(scene, "render", None)
        frame_start, frame_end = display_frame_range_for_asset(asset, scene)
        fps = effective_scene_fps(
            getattr(render, "fps", 1.0),
            getattr(render, "fps_base", 1.0),
        )
        duration = duration_from_frame_range(frame_start, frame_end, fps)
        if (
            normalize_frame_range_mode(getattr(asset, "frame_range_mode", ""))
            == FRAME_RANGE_MODE_TIME
        ):
            stored_duration = getattr(asset, "duration_seconds", duration) or duration
            try:
                duration = float(max(1, int(round(float(stored_duration)))))
            except (TypeError, ValueError, OverflowError):
                duration = float(max(1, int(round(duration))))
            duration_label = str(int(duration))
        else:
            duration_label = f"{duration:.2f}"
        lines.extend(
            (
                f"{translate('Start Frame')}: {frame_start}",
                f"{translate('End Frame')}: {frame_end}",
                f"{translate('Frame Count')}: {max(0, frame_end - frame_start + 1)}",
                f"{translate('Duration')}: {duration_label} {translate('Seconds')}",
                f"{translate('Range Mode')}: "
                f"{frame_range_mode_display_name(getattr(asset, 'frame_range_mode', ''), translate)}",
            )
        )

    lines.append(
        f"{translate('Render Mode')}: "
        f"{render_type_display_name(getattr(asset, 'render_type', ''), translate)}"
    )
    lines.append(f"{translate('Camera Name')}: {camera_name}")

    if source_value == "video_frame_range":
        resolution_key = normalize_frame_range_resolution(
            getattr(asset, "resolution", "")
        )
        resolution_data = FRAME_RANGE_RESOLUTIONS.get(resolution_key)
        resolution_label = (
            translate(resolution_data[0]) if resolution_data else resolution_key
        )
        lines.append(f"{translate('Resolution')}: {resolution_label}")

    tooltip_titles = {
        "camera": "Camera",
        "frame": "Key Frame",
        "video_frame_range": "Render Frame Range",
    }
    title = translate(
        tooltip_titles.get(source_value, getattr(source, "display_name", ""))
    )
    return title, tuple(lines)


def draw_render_source_tooltip(
    app: "AIStudio",
    asset: Any,
    translate: Translate,
    *,
    anchor: HoverRect | None = None,
) -> None:
    title, lines = render_source_tooltip_content(asset, translate)
    draw_text_tooltip(
        app,
        title,
        lines,
        auto_width=True,
        anchor=anchor,
        safe_rect=get_viewport_safe_rect(
            app.screen_width,
            app.screen_height,
            app.screen_scale,
            area_origin=False,
        ),
        preferred="BELOW",
        hovered=anchor is not None,
        hover_key=f"render_source:{id(asset)}",
        hover_delay_ms=0.0,
    )


def virtual_source_hover_suppressed(
    active_asset: Any,
    hovered_asset: Any,
    *,
    pending_open: bool,
    popup_visible: bool,
) -> bool:
    """Let the active config popup own hover feedback for its exact asset."""
    return active_asset is hovered_asset and (pending_open or popup_visible)


class RenderSourceConfigPopup:
    """Shared editor for image and media-list virtual render sources."""

    def __init__(self, widget_name: str, translate: Translate):
        self._popup_id = f"##RenderSourceCfg_{widget_name}"
        self._translate = translate
        self._pending_open = False
        self._popup_visible = False
        self._asset: Any | None = None
        self._asset_index = -1
        self._app: "AIStudio | None" = None
        self._camera_names: tuple[str, ...] = ()
        self._frame_drag = Drag(drag_style(), f"##render_frame_{widget_name}")
        self._frame_start_drag = Drag(drag_style(), f"##render_frame_start_{widget_name}")
        self._frame_end_drag = Drag(drag_style(), f"##render_frame_end_{widget_name}")
        self._duration_drag = Drag(drag_style(), f"##render_duration_{widget_name}")
        self._camera_dropdown = Dropdown(dropdown_style(), f"##render_camera_{widget_name}")
        self._resolution_dropdown = Dropdown(dropdown_style(), f"##render_resolution_{widget_name}")
        self._render_type_tile = EnumTile(
            enum_tile_style(),
            f"##render_type_{widget_name}",
        ).sound("switch")
        self._render_type_tile.on_item_hovered(self._on_render_type_item_hovered)
        self._frame_range_mode_tile = EnumTile(
            enum_tile_style(),
            f"##frame_range_mode_{widget_name}",
        ).sound("switch")

    def suppresses_hover_for(self, asset: Any) -> bool:
        return virtual_source_hover_suppressed(
            self._asset,
            asset,
            pending_open=self._pending_open,
            popup_visible=self._popup_visible,
        )

    def request_open(self, asset: Any, index: int) -> None:
        self._asset = asset
        self._asset_index = index
        source_value = str(getattr(getattr(asset, "source_type", None), "value", ""))
        if source_value == "video_frame_range":
            scene = bpy.context.scene
            self._camera_names = tuple(
                obj.name for obj in scene.objects if getattr(obj, "type", "") == "CAMERA"
            )
            if not getattr(asset, "camera_name", ""):
                camera = scene.camera
                if camera is not None and getattr(camera, "type", "") == "CAMERA":
                    asset.camera_name = camera.name
            asset.resolution = normalize_frame_range_resolution(
                getattr(asset, "resolution", "")
            )
            asset.frame_range_mode = normalize_frame_range_mode(
                getattr(asset, "frame_range_mode", "")
            )
            if (
                asset.frame_range_mode == FRAME_RANGE_MODE_TIME
                and float(getattr(asset, "duration_seconds", 0.0) or 0.0) <= 0.0
            ):
                start, end = asset.normalized_frame_range()
                render = scene.render
                asset.duration_seconds = duration_from_frame_range(
                    start,
                    end,
                    render.fps,
                    render.fps_base,
                )
            else:
                start, end = display_frame_range_for_asset(asset, scene)
            asset.frame_start = start
            asset.frame_end = end
        self._pending_open = True

    def draw(self, app: "AIStudio") -> None:
        if self._pending_open:
            imgui.open_popup(self._popup_id)
            self._pending_open = False

        asset = self._asset
        if asset is None:
            self._popup_visible = False
            return

        theme = get_theme()
        items = self._render_type_items()
        labels = tuple(text for _value, text in items)
        mode_labels = tuple(text for _value, text in self._frame_range_mode_items())
        tile_style = enum_tile_style()
        tile_padding_x = theme.spacing.card_padding[0] * 1.2
        tile_text_padding = max(4.0, imgui.get_style().frame_padding[0])
        preferred_tile_width = max(
            _enum_tile_preferred_width(
                labels,
                text_padding=tile_text_padding,
                container_padding=tile_padding_x,
                item_spacing=tile_style.spacing,
            ),
            _enum_tile_preferred_width(
                mode_labels,
                text_padding=tile_text_padding,
                container_padding=tile_padding_x,
                item_spacing=tile_style.spacing,
            ),
        )
        window_padding_x = max(0.0, float(imgui.get_style().window_padding[0]))
        safe = get_viewport_safe_rect(
            app.screen_width,
            app.screen_height,
            app.screen_scale,
            area_origin=False,
        )
        popup_width = _render_source_popup_width(
            preferred_tile_width,
            window_padding_x,
            safe.width,
        )
        imgui.set_next_window_size((popup_width, 0), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, theme.radius.window)
        popup_visible = imgui.begin_popup(self._popup_id)
        self._popup_visible = popup_visible
        if popup_visible:
            self._app = app
            imgui.push_style_var(imgui.StyleVar.FRAME_ROUNDING, theme.radius.control_inner)
            try:
                imgui.text(self._source_title(asset))
                imgui.dummy((0, 1))
                self._draw_render_type(asset, items)
                source_value = str(getattr(getattr(asset, "source_type", None), "value", ""))
                if source_value == "frame":
                    self._draw_frame(asset, theme)
                elif source_value == "video_frame_range":
                    self._draw_frame_range(asset, theme)
            finally:
                imgui.pop_style_var(1)
                imgui.end_popup()
                self._app = None
            # Virtual render-source fields are edited in-place (frame, camera,
            # render mode, frame range).  Keep those edits in the active model
            # snapshot so switching windows/models cannot drop them.
            persist = getattr(getattr(app, "client", None), "persist_state", None)
            if callable(persist):
                persist()
        imgui.pop_style_var(1)

    def _source_title(self, asset: Any) -> str:
        return render_source_title(asset, self._translate)

    def _render_type_items(self) -> tuple[tuple[RenderType, str], ...]:
        return tuple(
            (key, self._translate(data["label"]))
            for key, data in _RENDER_TYPE_DRAW_DATA.items()
        )

    def _frame_range_mode_items(self) -> tuple[tuple[str, str], ...]:
        return (
            (FRAME_RANGE_MODE_FRAMES, self._translate("By Frames")),
            (FRAME_RANGE_MODE_TIME, self._translate("By Time")),
        )

    def _draw_render_type(self, asset: Any, items) -> None:
        changed, render_type = configure_expanded_enum_tile(
            self._render_type_tile
        ).render(
            items,
            asset.render_type,
        )
        if changed:
            asset.render_type = render_type

    def _configure_drag(
        self,
        control: Drag,
        label: str,
        minimum: float,
        maximum: float,
        theme,
        *,
        speed: float = 1.0,
        fmt: str = "%d",
    ) -> Drag:
        control.range(minimum, maximum).speed(speed).fmt(fmt).text(self._translate(label))
        control.style(drag_style(rounding=theme.radius.control_inner)).track(theme.palette.input_area_bg)
        return control.size(-1)

    def _draw_frame(self, asset: Any, theme) -> None:
        imgui.dummy((0, theme.spacing.item_spacing[1]))
        scene_end = max(0, int(bpy.context.scene.frame_end))
        control = self._configure_drag(self._frame_drag, "Frame", 0, scene_end, theme)
        changed, value = control.render(float(asset.frame))
        if changed:
            asset.frame = max(0, min(scene_end, int(round(value))))

    def _draw_frame_range(self, asset: Any, theme) -> None:
        compact_gap = max(2.0, theme.spacing.item_spacing[1] * 0.5)
        imgui.dummy((0, compact_gap))
        camera_options = tuple((name, name) for name in self._camera_names)
        self._draw_combo(
            asset,
            "camera_name",
            "Camera",
            camera_options,
            "Select Camera" if camera_options else "No camera in the scene",
            theme,
        )
        imgui.dummy((0, compact_gap))
        self._draw_combo(
            asset,
            "resolution",
            "Resolution",
            tuple(
                (key, self._translate(label))
                for key, (label, _short_edge) in FRAME_RANGE_RESOLUTIONS.items()
            ),
            "720P",
            theme,
        )
        imgui.dummy((0, compact_gap))

        scene = bpy.context.scene
        scene_start = int(scene.frame_start)
        scene_end = int(scene.frame_end)
        minimum, maximum = sorted((scene_start, scene_end))
        end_maximum = max(
            maximum,
            int(getattr(asset, "frame_end", maximum)),
            int(getattr(asset, "frame_start", minimum)) + FRAME_RANGE_MAX_FRAMES - 1,
        )
        render = scene.render
        fps = effective_scene_fps(render.fps, render.fps_base)

        mode_items = self._frame_range_mode_items()
        mode = normalize_frame_range_mode(getattr(asset, "frame_range_mode", ""))
        changed, new_mode = configure_expanded_enum_tile(
            self._frame_range_mode_tile
        ).render(mode_items, mode)
        if changed:
            if new_mode == FRAME_RANGE_MODE_TIME:
                asset.duration_seconds = duration_from_frame_range(
                    asset.frame_start,
                    asset.frame_end,
                    fps,
                )
            asset.frame_range_mode = new_mode
            mode = new_mode
        else:
            asset.frame_range_mode = mode

        fps_label = f"{fps:.2f}".rstrip("0").rstrip(".")

        if mode == FRAME_RANGE_MODE_TIME:
            minimum_duration = 1
            maximum_duration = max(1, int(FRAME_RANGE_MAX_FRAMES / fps))
            duration = float(getattr(asset, "duration_seconds", 0.0) or 0.0)
            asset.duration_seconds = float(min(
                maximum_duration,
                max(minimum_duration, int(round(duration))),
            ))
            asset.frame_start, asset.frame_end = frame_range_from_duration(
                asset.frame_start,
                asset.duration_seconds,
                fps,
            )

        imgui.dummy((0, compact_gap))

        start_control = self._configure_drag(
            self._frame_start_drag,
            "Start Frame",
            minimum,
            maximum,
            theme,
        )
        changed, value = start_control.render(float(asset.frame_start))
        if changed:
            asset.frame_start = min(maximum, max(minimum, int(round(value))))
            if mode == FRAME_RANGE_MODE_TIME:
                asset.frame_start, asset.frame_end = frame_range_from_duration(
                    asset.frame_start,
                    asset.duration_seconds,
                    fps,
                )
            else:
                asset.frame_end = min(
                    end_maximum,
                    max(asset.frame_start, int(asset.frame_end)),
                )
                asset.frame_end = min(
                    asset.frame_end,
                    asset.frame_start + FRAME_RANGE_MAX_FRAMES - 1,
                )

        imgui.dummy((0, compact_gap))
        if mode == FRAME_RANGE_MODE_TIME:
            duration_control = self._configure_drag(
                self._duration_drag,
                "Duration (Seconds)",
                minimum_duration,
                maximum_duration,
                theme,
                speed=1.0,
                fmt="%d",
            )
            changed, value = duration_control.render(float(asset.duration_seconds))
            if changed:
                asset.duration_seconds = float(min(
                    maximum_duration,
                    max(minimum_duration, int(round(value))),
                ))
                asset.frame_start, asset.frame_end = frame_range_from_duration(
                    asset.frame_start,
                    asset.duration_seconds,
                    fps,
                )
            imgui.dummy((0, compact_gap))
            imgui.text_disabled(
                f"{self._translate('Frame Count')}: "
                f"{asset.frame_end - asset.frame_start + 1}  "
                f"{self._translate('End Frame')}: {asset.frame_end}  "
                f"{self._translate('Frame Rate')}: {fps_label} FPS"
            )
        else:
            end_control = self._configure_drag(
                self._frame_end_drag,
                "End Frame",
                minimum,
                end_maximum,
                theme,
            )
            changed, value = end_control.render(float(asset.frame_end))
            if changed:
                asset.frame_end = min(end_maximum, max(minimum, int(round(value))))
                asset.frame_start = max(minimum, min(int(asset.frame_start), asset.frame_end))
                asset.frame_end = min(
                    asset.frame_end,
                    asset.frame_start + FRAME_RANGE_MAX_FRAMES - 1,
                )
            asset.duration_seconds = duration_from_frame_range(
                asset.frame_start,
                asset.frame_end,
                fps,
            )
            imgui.dummy((0, compact_gap))
            imgui.text_disabled(
                f"{self._translate('Duration')}: "
                f"{asset.duration_seconds:.2f} {self._translate('Seconds')}  "
                f"{self._translate('Frame Rate')}: {fps_label} FPS"
            )

        imgui.dummy((0, compact_gap))
        imgui.text_disabled(
            self._translate("Maximum supported: %d frames") % FRAME_RANGE_MAX_FRAMES
        )
        max_megabytes = FRAME_RANGE_MAX_FILE_BYTES // (1024 * 1024)
        imgui.text_disabled(
            self._translate("Maximum upload size: %d MB") % max_megabytes
        )

        imgui.dummy((0, compact_gap))
        button_width = max(1.0, imgui.get_content_region_avail()[0])
        button_scope = push_button_primary()
        self._app.font_manager.push_h1_font(24)
        try:
            button_height = max(
                32.0,
                imgui.get_text_line_height() + imgui.get_style().frame_padding[1] * 2.0,
            )
            clicked = CustomWidgets.button(
                self._translate("Use Scene Frame Range"),
                (button_width, button_height),
            )
        finally:
            self._app.font_manager.pop_font()
            button_scope.pop()
        if clicked:
            asset.frame_start = minimum
            asset.frame_end = min(maximum, minimum + FRAME_RANGE_MAX_FRAMES - 1)
            asset.duration_seconds = duration_from_frame_range(
                asset.frame_start,
                asset.frame_end,
                fps,
            )

    def _draw_combo(
        self,
        asset: Any,
        attribute: str,
        label: str,
        options: tuple[tuple[str, str], ...],
        empty_label: str,
        theme,
    ) -> None:
        imgui.text(self._translate(label))
        current = str(getattr(asset, attribute, ""))
        labels = dict(options)
        preview = labels.get(current, current or self._translate(empty_label))
        disabled = not options
        if disabled:
            imgui.begin_disabled(True)
        try:
            control = (
                self._camera_dropdown
                if attribute == "camera_name"
                else self._resolution_dropdown
            )
            control.style(dropdown_style(rounding=theme.radius.control_inner)).size(-1, 0)
            changed, value = control.render(preview, list(options), current)
            if changed:
                setattr(asset, attribute, value)
        finally:
            if disabled:
                imgui.end_disabled()

    def _on_render_type_item_hovered(self, idx: int, value: object, _text: str) -> None:
        if self._app is None:
            return
        data = _RENDER_TYPE_DRAW_DATA.get(value, {})
        anchor = HoverRect(imgui.get_item_rect_min(), imgui.get_item_rect_max())
        title = self._translate(data.get("title", ""))
        tips = tuple(self._translate(tip) for tip in data.get("tips", ()) if tip)
        # Keep the preview asset local and packaged, while reusing the shared
        # image tooltip layout and asynchronous texture loading path.
        from .images import AppHelperDraw
        from ..gui.texture import TexturePool

        AppHelperDraw.draw_image_preview_tooltip(
            self._app,
            TexturePool.get_tex_id(
                _RENDER_PREVIEW_IMAGES.get(
                    value,
                    _RENDER_PREVIEW_IMAGES[RenderType.CAMERA_RENDER],
                )
            ),
            title,
            note=tips[0] if tips else "",
            details=tips[1] if len(tips) > 1 else "",
            button_id=f"##RenderTypePreview_{idx}",
            anchor=anchor,
            preferred="BELOW",
            hover_key=f"render_type:{idx}",
            hover_delay_ms=0.0,
            min_window_width=max(260.0, float(data.get("width", 500))),
        )
