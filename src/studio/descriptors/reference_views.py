"""Present four named owners using the original reference-image queue and tools."""
from __future__ import annotations

from typing import TYPE_CHECKING

from slimgui import imgui

from ...i18n import _T
from ...utils import get_pref
from ..core.tripo_multiview import MULTIVIEW_MODE
from ..gui.app.themes import get_theme
from ..gui.asset_drag import current_asset_payload, get_asset_drag
from ..gui.asset_drag_payload import iter_asset_payloads
from ..gui.multiview_reference_drop import drop_multiview_assets, plan_multiview_drop
from ..gui.components.reference_views import ReferenceViewQueue, ReferenceViewSlot
from ..gui.controls import Box, BoxStyle
from ..gui.texture import TexturePool
from ..gui.reference_drop_targets import (
    drop_reference_asset, freeze_reference_destination, reference_drop_allowed,
    reference_drop_label,
)
from .asset_list import _calc_asset_grid
from .media_tool_ui import draw_media_tool_toolbar
from .images import AppHelperDraw, StudioImagesDescriptor

if TYPE_CHECKING:
    from ..panels.app import AIStudio
    from ..clients.wrapper import StudioWrapper
    from .base import WidgetDescriptor


VIEW_PARAMETER_NAMES = ("reference_images", "back_view", "left_view", "right_view")
VIEW_DIRECTIONS = ("front", "back", "left", "right")
VIEW_LABELS = ("Front *", "Back (Opt.)", "Left (Opt.)", "Right (Opt.)")
VIEW_EMPTY_ICONS = (
    "media/reference_view_front", "media/reference_view_back",
    "media/reference_view_left", "media/reference_view_right",
)


def multiview_descriptors(widgets: list[WidgetDescriptor], wrapper: StudioWrapper) -> tuple[StudioImagesDescriptor, ...]:
    client = wrapper.studio_client
    if client is None or client.get_value("input_mode") != MULTIVIEW_MODE:
        return ()
    by_name = {widget.widget_name: widget for widget in widgets if isinstance(widget, StudioImagesDescriptor)}
    names = VIEW_PARAMETER_NAMES
    if not all(name in by_name for name in names):
        return ()
    return tuple(by_name[name] for name in names)


class MultiviewReferenceInputs:
    def __init__(self) -> None:
        self.queue = ReferenceViewQueue("MultiviewReferences")

    def render(self, descriptors: tuple[StudioImagesDescriptor, ...], wrapper: StudioWrapper, app: AIStudio) -> None:
        theme = get_theme()
        pref = get_pref()
        gap = theme.spacing.item_spacing[0]
        front = descriptors[0]
        payload = current_asset_payload(app)
        batch = payload is not None and len(iter_asset_payloads(payload)) > 1
        plan = plan_multiview_drop(descriptors, payload) if batch else None
        cell_rects: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
        descriptors_by_name = {widget.widget_name: widget for widget in descriptors}
        slots = tuple(ReferenceViewSlot(widget.widget_name, _T(label), icon)
                      for widget, label, icon in zip(descriptors, VIEW_LABELS, VIEW_EMPTY_ICONS))
        for widget in descriptors:
            widget._frame_theme = theme
            widget._refresh_managed_asset_context(wrapper, app)
            widget._poll_texture_sources()

        def draw_cell(slot: ReferenceViewSlot, size: float) -> None:
            widget = descriptors_by_name[slot.key]
            filled = bool(len(widget.value))
            if filled:
                result = widget.display_image_with_close(app, widget.value[0], size, 0, label=slot.label)
            else:
                result = widget.display_upload_image(app, size, label=slot.label, icon_name=slot.empty_icon)
            if result is not None:
                cell_rects[slot.key] = (result.pmin, result.pmax)
            if result is not None and payload is not None and not batch:
                mode, index = ("replace", 0) if filled else ("append", None)
                suffix = "0:replace" if filled else "append"
                get_asset_drag(app).register_target(
                    f"reference:{id(widget.value)}:{suffix}", result.pmin, result.pmax,
                    reference_drop_label(widget, payload, target_index=index, mode=mode),
                    lambda value: drop_reference_asset(app, widget, value, target_index=index, mode=mode),
                    accepts=reference_drop_allowed(widget, payload, target_index=index, mode=mode),
                    priority=20, freeze=lambda: freeze_reference_destination(app, widget), materials=True,
                )

        with Box(front.resolve_box(), "##MultiviewReferenceGroup"):
            group_min = tuple(imgui.get_cursor_screen_pos())
            group_width = imgui.get_content_region_avail()[0]
            app.generation_panel.draw_reference_header(_T("Reference Images"), VIEW_PARAMETER_NAMES)
            imgui.push_style_var(imgui.StyleVar.FRAME_PADDING, (gap, gap))
            try:
                style = BoxStyle(max(front.frame_rounding(), theme.radius.card), front.col_widget)
                with Box(style, "##ReferenceQueue").flags(child_flags=front.flags):
                    # Match the original small cells, with readable persistent direction captions.
                    app.font_manager.push_content_font()
                    try:
                        minimum_size = max(imgui.calc_text_size(slot.label)[0] for slot in slots) + 18.0
                    finally:
                        app.font_manager.pop_font()
                    size = max(pref.reference_asset_cell_size, minimum_size)
                    layout = _calc_asset_grid(front._get_stable_cell_size(theme), len(slots), gap, size)
                    pmin, pmax = self.queue.render(slots, layout=layout, row_gap=gap, draw_cell=draw_cell)
                    front._handle_cell_size_drag(pref, pmin, pmax)
                    front._handle_cell_size_wheel(pref, pmin, pmax)
                    for widget in descriptors:
                        widget.after_asset_grid(wrapper, app)
            finally:
                imgui.pop_style_var()
            next_target = next((widget for widget in descriptors if not len(widget.value)), None)
            if next_target is not None:
                draw_media_tool_toolbar(
                    next_target, wrapper, app, id_prefix="MultiviewReference",
                    tooltip_drawer=AppHelperDraw.draw_tips_with_title,
                )
            if plan is not None:
                group_max = (group_min[0] + group_width,
                             max(imgui.get_cursor_screen_pos()[1], imgui.get_item_rect_max()[1]))
                get_asset_drag(app).register_target(
                    "reference:multiview:batch", group_min, group_max, plan.label,
                    lambda value: drop_multiview_assets(app, descriptors, value),
                    accepts=not plan.issue, priority=30, prepare=False,
                )
                hovered = (imgui.is_window_hovered(imgui.HoveredFlags.ALLOW_WHEN_BLOCKED_BY_ACTIVE_ITEM
                                                  | imgui.HoveredFlags.CHILD_WINDOWS)
                           and imgui.is_mouse_hovering_rect(group_min, group_max))
                if not plan.issue and hovered:
                    for widget, item in zip(plan.targets, plan.items):
                        path = item.preview_path or (item.path if item.media_kind == "image" else "")
                        icon = TexturePool.get_tex_id_async(path, max_dimension=256) if path else TexturePool.get_tex_id("generation/image")
                        texture = TexturePool.get_tex(icon)
                        if texture is not None:
                            self.queue.draw_drop_preview(
                                *cell_rects[widget.widget_name], icon,
                                (texture.width, texture.height), theme.radius.control,
                            )
