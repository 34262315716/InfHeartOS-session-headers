from __future__ import annotations

import math
from typing import TYPE_CHECKING

from slimgui import imgui

from .channel_filter_panel import ChannelFilterPanel
from .types import AIStudioPanelType
from .utils import _T
from ..descriptors.images import AppHelperDraw
from ..descriptors.asset_list import (AssetListDescriptorBase, REFERENCE_CELL_SIZE_DEFAULT,
                                      REFERENCE_CELL_SIZE_MAX, REFERENCE_CELL_SIZE_MIN)
from ..descriptors.reference_views import MultiviewReferenceInputs, multiview_descriptors
from ..clients.reference_workflow import capture_reference_input, clear_references
from ..gui.app.style_scopes import (
    push_panel_body,
    push_scrollbar,
)
from ..gui.app.themes import get_theme
from ..gui.app.themes.presentation import workspace_colors
from ..gui.controls import (
    Box,
    Dropdown,
    BoxStyle,
    Button,
    IconButton,
    IconButtonStyle,
    icon_button_style,
    decorated_control_metrics,
    dropdown_style,
    text_button_style,
)
from ..gui.components.hover_slider_popover import HoverSliderPopover, HoverSliderSpec
from ..gui.header_close import draw_header_close_button
from ..gui.panel_header import PanelHeaderState, draw_panel_header
from ..gui.material_symbols import material_icon
from ..gui.generation_controls import (
    GenerationSubmitButton,
    ModelPinOrder,
    PlaceholderToggle,
    draw_generation_model_dropdown,
    emit_generation_pattern,
)
from ..core.generation_placeholders import SWITCH as PLACEHOLDER_SWITCH
from ..component.generation_placeholder_view import place_for_tasks
from ..gui.paint import (
    draw_ellipsized_text,
    draw_smooth_gradient_rect_filled,
    draw_smooth_rect,
    stroke_layers,
)
from ..gui.texture import TexturePool
from ..gui.widgets import mouse_hovering_rect, with_child
from ..gui.window_bounds import get_viewport_safe_rect
from ..gui.tooltip import request_item_tooltip
from ..training.observation import anchor as training_anchor
from ..training.observation import consume_generation_submit
from ...utils import get_pref

if TYPE_CHECKING:
    from .app import AIStudio
    from ..clients.wrapper import StudioWrapper
    from ..descriptors.base import WidgetDescriptor
    from ..gui.app.themes import Theme


_PANEL_HEADER_CONFIG: dict[AIStudioPanelType, dict] = {
    AIStudioPanelType.IMAGE_GENERATION: {
        "icon": "generation/image",
        "title": "Image Generator",
        "label": "Image",
    },
    AIStudioPanelType.VIDEO_GENERATION: {
        "icon": "generation/video",
        "title": "Video Generator",
        "label": "Video",
    },
    AIStudioPanelType.MODEL_GENERATION: {
        "icon": "generation/model",
        "title": "Model Generator",
        "label": "Model",
    },
    AIStudioPanelType.SPLAT_GENERATION: {
        "icon": material_icon("splat"),
        "title": "Gaussian Splat Generator",
        "label": "Gaussian Splat",
    },
    AIStudioPanelType.AUDIO_GENERATION: {
        "icon": "material_symbols/graphic_eq",
        "title": "Audio Generator",
        "label": "Audio",
    },
    AIStudioPanelType.TEXT_GENERATION: {
        "icon": "generation/text",
        "title": "Text Generator",
        "label": "Text",
    },
}

_MODEL_EMPTY_ORBIT_STEP = math.pi * 2 / 10
_MODE_SWITCH_SKELETON_ROWS = (1.0, 0.72, 0.86, 0.58)


class GenerationPanel:
    def __init__(self, app: "AIStudio"):
        self.app = app
        self._submit_button = GenerationSubmitButton()
        self._placeholder_toggle = PlaceholderToggle("##GenerationPlaceholder")
        self._multiview_references = MultiviewReferenceInputs()
        self._panel_header = PanelHeaderState()
        self.header_uv_scroll = 0
        self._header_title_size_cache: dict[
            tuple[str, float], tuple[object, tuple[float, float]]
        ] = {}
        self.channel_filter_panel = ChannelFilterPanel(
            app,
            ident_suffix="Generation",
            anchor_to_trigger=False,
        )
        self._model_dropdown = Dropdown(dropdown_style(), "##ModelSelect")
        self._model_pins = ModelPinOrder(app)
        self._model_pins.bind(self._model_dropdown)
        self._last_drawn_panel: AIStudioPanelType | None = None
        self._reference_header_rects: dict[tuple[str, ...], tuple[tuple[float, float], tuple[float, float]]] = {}
        self._reference_size_popovers: dict[tuple[str, ...], HoverSliderPopover] = {}

    def model_popup_hit_test(self, position: tuple[float, float]) -> bool:
        """Whether a panel-owned popup (model list, reference size popover) covers ``position``."""
        if self._model_dropdown.popup_hit_test(position):
            return True
        return any(popover.popup_hit_test(position) for popover in self._reference_size_popovers.values())

    def draw(self):
        self.draw_panel(AIStudioPanelType.IMAGE_GENERATION)
        self.draw_panel(AIStudioPanelType.VIDEO_GENERATION)
        self.draw_panel(AIStudioPanelType.MODEL_GENERATION)
        self.draw_panel(AIStudioPanelType.SPLAT_GENERATION)

    def draw_panel(self, panel_type: AIStudioPanelType):
        if self.app.active_panel != panel_type:
            return
        mode_changed = self._last_drawn_panel not in (None, panel_type)
        self._last_drawn_panel = panel_type
        panel_config = _PANEL_HEADER_CONFIG.get(panel_type, {})
        # The header and body belong to the same draw pass; reuse this
        # resolved theme for the divider and body setup instead of resolving it
        # again immediately after drawing the header.
        theme = get_theme()
        imgui.push_style_var_x(imgui.StyleVar.CELL_PADDING, theme.spacing.panel_header_cell_padding[0])
        imgui.push_style_var_y(imgui.StyleVar.ITEM_SPACING, 0)

        self.draw_panel_chrome(panel_config, theme=theme)
        shell = self.app.studio_shell
        colors = theme.palette

        # 生成面板
        if True:
            body_scope = push_panel_body()

            if not self.app.generation_interface_ready:
                self.draw_model_list_empty_state()
                body_scope.pop()
                imgui.pop_style_var(2)
                return

            flags = 0
            flags |= imgui.ChildFlags.FRAME_STYLE
            item_spacing = imgui.get_style().item_spacing
            gen_btn_height = 88 * max(1.0, imgui.get_style().font_scale_main)
            sb_scope = push_scrollbar(colors.input_area_bg)
            # 交给 ImGui 根据内容高度决定是否显示滚动条。固定 viewport
            # 仍由负高度保证；无需强制为短内容保留一条空滚动槽。
            with with_child("Outer", (0, -(gen_btn_height + item_spacing[1])), flags):
                if mode_changed:
                    # 模式切换的首帧先占满固定 viewport。模型与描述器虽会在
                    # handler_update 中同步，但旧 child 的滚动/测量结果仍可能被
                    # ImGui 沿用一帧；骨架屏隔离这次布局交接，底部按钮不再跳动。
                    self._draw_mode_switch_skeleton(colors)
                else:
                    self.draw_clients()
                    wrapper = self.app.client_wrapper

                    input_widgets = self.app.get_widgets_by_category("Input")
                    # 一次性把 prompt 高级面板 / 尺寸 tooltip 等面板层回调挂到对应 widget(幂等),
                    # 不再每帧给每个 widget add/remove 全局钩子。
                    self.app.widget_hooks.bind(input_widgets)
                    self._reference_header_rects.clear()
                    self._draw_input_widgets(input_widgets, wrapper, colors)
            sb_scope.pop()

            # 底部按钮
            if True:
                full_width = imgui.get_content_region_avail()[0]
                label = self.app.generation_button_label
                # The placeholder switch sits left of the generate button, as tall as it.
                toggle_width = min(gen_btn_height, full_width * .25)
                if self._placeholder_toggle.render((toggle_width, gen_btn_height), PLACEHOLDER_SWITCH.enabled):
                    self.app.set_generation_placeholder(not PLACEHOLDER_SWITCH.enabled)
                imgui.same_line(0., item_spacing[0])
                clicked, _button_min, button_max = self._submit_button.render(
                    self.app,
                    "##GenerationSubmit",
                    (max(1., full_width - toggle_width - item_spacing[0]), gen_btn_height),
                    label,
                    campaign_price=self.app.generation_button_campaign,
                )
                prompt_drag = getattr(self.app, "prompt_drag", None)
                if prompt_drag is not None and panel_type != AIStudioPanelType.SPLAT_GENERATION:
                    mode = "image" if panel_type == AIStudioPanelType.IMAGE_GENERATION else "video"

                    def accepts(payload, expected_mode=mode):
                        if str(getattr(payload, "mode", "")) != expected_mode:
                            return _T("This prompt bundle belongs to another generation mode")
                        if not self.app.generation_interface_ready:
                            return _T("Generation is still loading")
                        return True

                    def on_drop(payload, expected_mode=mode):
                        return self.app.submit_prompt_drag_generation(payload, expected_mode)

                    prompt_drag.register_target(
                        "generation-submit:" + panel_type.value,
                        (_button_min, button_max),
                        accepts,
                        on_drop,
                        _T("Release to generate {mode}").format(mode=_T(panel_config.get("label", "Image"))),
                        priority=100,
                        revision=(panel_type.value, self.app.client_wrapper.model_name),
                    )
                training_anchor(self.app, "generation.submit", (*_button_min, button_max[0] - _button_min[0], button_max[1] - _button_min[1]))
                if clicked and not consume_generation_submit(self.app):
                    history = self.app.client.history
                    before = {item.task_id for item in history.items[:64]}
                    if self.app.client.add_task(self.app.state):
                        self.app.push_success_message(_T("Task submitted. Please wait for the result."))
                        # With the placeholder switch on, each new task gets a box or a board in the scene.
                        place_for_tasks([item for item in history.items[:64] if item.task_id not in before])
                shell._panel_align_bottom_y = button_max[1]
            body_scope.pop()

        imgui.pop_style_var(2)

    def draw_reference_header(self, title: str, names: tuple[str, ...]) -> None:
        """Keep the module action in the title row without competing with assets."""
        client = self.app.client
        theme = get_theme()
        origin = imgui.get_cursor_screen_pos()
        width = max(0., imgui.get_content_region_avail()[0])
        height = max(24., imgui.get_font_size() + 6.)
        button_size = min(height, width * .5)
        button_min = (origin[0] + width - button_size, origin[1])
        button_max = (origin[0] + width, origin[1] + height)
        size_min = (max(origin[0], button_min[0] - 2. - button_size), origin[1])
        size_max = (size_min[0] + button_size, button_max[1])
        text_max = (max(origin[0], size_min[0] - 8.), button_max[1])
        truncated = draw_ellipsized_text(imgui.get_window_draw_list(), origin, text_max,
                                         title, theme.palette.text, align=(0., .5))
        colors = theme.controls.buttons.secondary
        style = icon_button_style(colors.fill, colors.label, rounding=theme.radius.control_inner)
        self._draw_reference_size_control(names, style, size_min, size_max)
        imgui.set_cursor_screen_pos(button_min)
        count = sum(len(client.get_value(name)) for name in names)
        imgui.begin_disabled(count == 0)
        clicked = IconButton(style, "##ClearReferenceModule").size(button_size, height).icon_size(height * .7).render(material_icon("delete"))
        self._reference_header_rects[names] = (button_min, button_max)
        hovered = imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED)
        imgui.end_disabled()
        if hovered:
            request_item_tooltip(_T("Clear this reference group ({count})").format(count=count))
        elif truncated and mouse_hovering_rect(origin, text_max):
            request_item_tooltip(title)
        if clicked and count:
            self.app.clear_confirm.request(
                "references", _T("Clear this reference group?"), (button_min, button_max),
                lambda: self._queue_reference_clear(names),
            )
        imgui.set_cursor_screen_pos(origin)
        imgui.dummy((width, height))

    def _draw_reference_size_control(self, names: tuple[str, ...], style: IconButtonStyle,
                                     lo: tuple[float, float], hi: tuple[float, float]) -> None:
        """Thumbnail size icon; hovering opens a slider that also teaches the Ctrl + MMB gesture."""
        imgui.set_cursor_screen_pos(lo)
        height = hi[1] - lo[1]
        IconButton(style, "##ReferenceSizeModule").size(hi[0] - lo[0], height).icon_size(height * .7).render(
            "material_symbols/photo_size_select_large")
        trigger_min, trigger_max = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        hovered = imgui.is_item_hovered()
        popover = self._reference_size_popovers.get(names)
        if popover is None:
            popover = self._reference_size_popovers[names] = HoverSliderPopover(
                "##ReferenceSize" + "|".join(names))
        pref = get_pref()
        result = popover.render(trigger_min, trigger_max, hovered, HoverSliderSpec(
            value=float(pref.reference_asset_cell_size),
            minimum=REFERENCE_CELL_SIZE_MIN,
            maximum=REFERENCE_CELL_SIZE_MAX,
            label=_T("Reference Image Size"),
            hint=_T("Tip: hold Ctrl and drag the middle mouse button up or down over the references, "
                    "or Ctrl + scroll, to resize reference images"),
            reset_value=REFERENCE_CELL_SIZE_DEFAULT,
        ))
        if result.changed:
            new_size = int(round(result.value))
            if new_size != int(pref.reference_asset_cell_size):
                pref.reference_asset_cell_size = new_size

    def _queue_reference_clear(self, names: tuple[str, ...]) -> None:
        client = self.app.client
        guards = tuple(capture_reference_input(client, name) for name in names)

        def apply(_context) -> None:
            if self.app.client is not client or not all(guard.valid() for guard in guards):
                return
            undo = clear_references(client, names)

            def restore() -> None:
                if not undo.restore(client):
                    self.app.push_warning_message(_T("References changed; undo is no longer available"))
                self.app._tag_host_redraw()

            self.app.bubble_logger.push_action_message(
                _T("Cleared {count} references").format(count=undo.count), _T("Undo"), restore)
            self.app._tag_host_redraw()

        self.app.schedule_action(apply)

    def _draw_mode_switch_skeleton(self, colors) -> None:
        """Draw one stable placeholder frame while generation modes hand off."""
        origin = imgui.get_cursor_screen_pos()
        width, height = imgui.get_content_region_avail()
        theme = get_theme()
        gap = max(8.0, imgui.get_style().item_spacing[1])
        row_h = max(18.0, decorated_control_metrics()[0])
        rounding = min(theme.radius.card, row_h * 0.5)
        fill = imgui.get_color_u32(colors.surface)
        muted = imgui.get_color_u32(colors.divider)
        dl = imgui.get_window_draw_list()

        y = origin[1]
        for index, width_ratio in enumerate(_MODE_SWITCH_SKELETON_ROWS):
            if y + row_h > origin[1] + height:
                break
            row_width = max(0.0, width * width_ratio)
            dl.add_rect_filled(
                (origin[0], y),
                (origin[0] + row_width, y + row_h),
                fill if index == 0 else muted,
                rounding,
            )
            y += row_h + gap

        # 占用整个 child 的可用高度，避免首帧内容测量影响滚动范围。
        imgui.dummy((max(0.0, width), max(0.0, height)))

    def _draw_input_widgets(self, widgets: list["WidgetDescriptor"], wrapper: "StudioWrapper", colors) -> None:
        visible_widgets = [widget for widget in widgets if widget.is_visible()]
        view_widgets = multiview_descriptors(visible_widgets, wrapper)
        index = 0
        while index < len(visible_widgets):
            widget = visible_widgets[index]
            index += 1
            if widget in view_widgets:
                if widget is view_widgets[0]:
                    for view_widget in view_widgets:
                        self._prepare_widget_style(view_widget, colors, grouped=True)
                    origin = tuple(imgui.get_cursor_screen_pos())
                    self._multiview_references.render(view_widgets, wrapper, self.app)
                    self._observe_widget(widget, origin)
                continue
            group = widget.group
            if not group:
                self._prepare_widget_style(widget, colors)
                origin = tuple(imgui.get_cursor_screen_pos())
                widget.display(wrapper, self.app)
                self._observe_widget(widget, origin)
                continue

            group_widgets = [widget]
            while index < len(visible_widgets) and visible_widgets[index].group == group:
                group_widgets.append(visible_widgets[index])
                index += 1
            self._draw_widget_group(group_widgets, wrapper, colors)

    def _observe_widget(self, widget: "WidgetDescriptor", origin: tuple[float, float]) -> None:
        name = str(widget.widget_name).casefold()
        target = "generation.references" if isinstance(widget, AssetListDescriptorBase) else "generation.prompt" if name == "prompt" else ""
        if target:
            end = imgui.get_cursor_screen_pos()
            window = imgui.get_window_pos()
            size = imgui.get_window_size()
            left, top = max(origin[0], window[0]), max(origin[1], window[1])
            right = min(origin[0] + imgui.get_content_region_avail()[0], window[0] + size[0])
            bottom = min(end[1], window[1] + size[1])
            if right > left and bottom > top:
                training_anchor(self.app, target, (left, top, right - left, bottom - top))

    def _prepare_widget_style(self, widget: "WidgetDescriptor", colors, *, grouped: bool = False) -> None:
        widget.col_bg = colors.bg_base
        widget.col_widget = colors.surface
        if isinstance(widget, AssetListDescriptorBase):
            widget.reference_header_draw = None if grouped else self.draw_reference_header

    def _draw_widget_group(self, widgets: list["WidgetDescriptor"], wrapper: "StudioWrapper", colors) -> None:
        if not widgets:
            return

        theme = get_theme()
        group_key = widgets[0].group or widgets[0].widget_name
        group_id = f"##ParamGroup_{widgets[0].widget_name}_{group_key}"
        group_style = BoxStyle(theme.radius.card, fill=colors.bg_base)

        with Box(group_style, group_id):
            title = widgets[0].group_display_name
            names = tuple(widget.widget_name for widget in widgets if isinstance(widget, AssetListDescriptorBase))
            if title:
                if names:
                    self.draw_reference_header(title, names)
                else:
                    imgui.text(title)
            for widget in widgets:
                self._prepare_widget_style(widget, colors, grouped=bool(title))
                origin = tuple(imgui.get_cursor_screen_pos())
                widget.display_group_content(wrapper, self.app)
                self._observe_widget(widget, origin)

    def _emit_seamless_pattern(
        self,
        pmin: tuple[float, float],
        pmax: tuple[float, float],
        scroll: float,
        rounding: float | None = None,
        scale: float = 240.0,
        theme: Theme | None = None,
    ) -> None:
        """Keep the gallery adapter on the shared generation pattern."""
        emit_generation_pattern(
            pmin,
            pmax,
            scroll,
            rounding=rounding,
            scale=scale,
            theme=theme,
        )

    def _draw_header(self, panel_config: dict, *, theme: Theme | None = None) -> None:
        result = draw_panel_header(self.app.font_manager, self._panel_header, "##Header",
            str(panel_config.get("title", "InfHeartOS")),
            str(panel_config.get("icon", "illustrations/headers/lite")),
            label=str(panel_config.get("label", "")), theme=theme)
        if result.closed:
            self.app.close_panel()

    def draw_panel_chrome(self, panel_config: dict, *, theme: Theme) -> None:
        """Capsule header, its divider and the gap above the body, shared by the generation-family panels.

        Callers push the header cell padding and a zero vertical item spacing around it, as draw_panel does.
        """
        dummy_size = 0, 26 / 2
        self._draw_header(panel_config, theme=theme)

        # 补足 header 底部留白,使其与顶部/两侧视觉一致(否则胶囊紧贴分隔线显得局促)。
        imgui.dummy((0, dummy_size[1] * 0.5))

        # 横线:header 与正文之间的分隔,横向与内容区左右边缘对齐。
        shell = self.app.studio_shell
        divider_y = imgui.get_cursor_screen_pos()[1] + dummy_size[1] * 0.5
        imgui.get_window_draw_list().add_line(
            (shell._content_left_x, divider_y),
            (shell._content_right_x, divider_y),
            imgui.get_color_u32(theme.palette.divider),
            theme.spacing.divider_thickness,
        )
        imgui.dummy(dummy_size)
        imgui.dummy((dummy_size[0], dummy_size[1] - 8))

    def _draw_pad_gradient(self, pmin, pmax, rounding: float, flags, c_left, c_right):
        """圆角矩形/圆形的横向渐变底(左 c_left → 右 c_right)。"""
        dl = imgui.get_window_draw_list()
        draw_smooth_gradient_rect_filled(
            dl,
            pmin,
            pmax,
            c_left,
            c_right,
            rounding,
            target="surfaces",
        )

    def _draw_pad_stroke(self, pmin, pmax, rounding: float, flags, *, theme=None):
        """外描边(最外层)+ 内描边(紧贴外层的第二层),颜色与线宽均取自当前主题的 window.stroke。"""
        dl = imgui.get_window_draw_list()
        stroke = (theme if theme is not None else get_theme()).controls.window.stroke
        thickness = stroke.thickness
        if stroke.outer:
            col = imgui.get_color_u32(stroke.outer)
            draw_smooth_rect(dl, pmin, pmax, col, rounding, thickness, target="surfaces")
        if stroke.inner:
            pmin = pmin[0] + thickness, pmin[1] + thickness
            pmax = pmax[0] - thickness, pmax[1] - thickness
            rounding -= thickness
            col = imgui.get_color_u32(stroke.inner)
            draw_smooth_rect(dl, pmin, pmax, col, rounding, thickness, target="surfaces")

    def _draw_header_close_button(
        self, diameter: float, _rounding: float, *, theme: Theme | None = None,
    ) -> None:
        if draw_header_close_button("##HeaderClose", diameter, theme=theme):
            self.app.close_panel()

    def draw_model_list_empty_state(self):
        aw, ah = imgui.get_content_region_avail()
        flags = imgui.ChildFlags.FRAME_STYLE
        no_scroll = imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE
        theme = get_theme()
        colors = workspace_colors(theme)
        imgui.push_style_var(imgui.StyleVar.CHILD_ROUNDING, theme.radius.card)
        imgui.push_style_color(imgui.Col.CHILD_BG, colors["empty_bg"])
        with with_child("##ModelListEmpty", (aw, ah), child_flags=flags, window_flags=no_scroll):
            pmin = imgui.get_cursor_screen_pos()
            cw, ch = imgui.get_content_region_avail()
            pmax = (pmin[0] + cw, pmin[1] + ch)
            retry_clicked = imgui.invisible_button("##ModelListRetry", (cw, ch))
            if retry_clicked and not self.app.state.model_list_loading:
                self.app.state.fetch_model_list(force=True)
            dl = imgui.get_window_draw_list()
            is_loading = self.app.state.model_list_loading
            self._draw_model_list_empty_effects(dl, pmin, pmax, is_loading)
            self._draw_model_list_empty_text(dl, pmin, pmax, is_loading)
        imgui.pop_style_color(1)
        imgui.pop_style_var(1)

    def _draw_model_list_empty_effects(self, dl, pmin, pmax, is_loading: bool):
        colors = workspace_colors(get_theme())
        width = pmax[0] - pmin[0]
        height = pmax[1] - pmin[1]
        cx = (pmin[0] + pmax[0]) * 0.5
        cy = (pmin[1] + pmax[1]) * 0.5
        t = imgui.get_time()
        max_radius = min(width, height) * 0.42

        bg_top = imgui.get_color_u32(colors["empty_top"])
        bg_bot = imgui.get_color_u32(colors["empty_bottom"])
        dl.add_rect_filled_multi_color(pmin, pmax, bg_top, bg_top, bg_bot, bg_bot)

        grid_step = 28
        grid_col = imgui.get_color_u32(colors["empty_grid"])
        x = pmin[0] - (t * 18) % grid_step
        while x < pmax[0]:
            dl.add_line((x, pmin[1]), (x, pmax[1]), grid_col, 1)
            x += grid_step
        y = pmin[1] - (t * 12) % grid_step
        while y < pmax[1]:
            dl.add_line((pmin[0], y), (pmax[0], y), grid_col, 1)
            y += grid_step

        for i in range(4):
            phase = (t * 0.45 + i * 0.25) % 1.0
            radius = phase * max_radius
            alpha = (1.0 - phase) * 0.28
            ring_col = imgui.get_color_u32((*colors["empty_ring"][:3], alpha))
            dl.add_circle((cx, cy - height * 0.08), radius, ring_col, 72, 1.5)

        glow_pulse = 0.55 + 0.45 * math.sin(t * 2.2)
        glow_col = imgui.get_color_u32((*colors["empty_ring"][:3], 0.08 * glow_pulse))
        dl.add_circle_filled((cx, cy - height * 0.08), max_radius * 0.22, glow_col, 48)

        orbit_rx = max_radius * 0.62
        orbit_ry = orbit_rx * 0.42
        for i in range(10):
            angle = t * 1.35 + i * _MODEL_EMPTY_ORBIT_STEP
            dot_x = cx + math.cos(angle) * orbit_rx
            dot_y = cy - height * 0.08 + math.sin(angle) * orbit_ry
            twinkle = 0.35 + 0.65 * (0.5 + 0.5 * math.sin(t * 4.5 + i * 1.3))
            dot_col = imgui.get_color_u32((*colors["empty_dot"][:3], twinkle))
            dl.add_circle_filled((dot_x, dot_y), 2.2 + twinkle, dot_col, 12)

        arc_cy = cy - height * 0.08
        arc_radius = max_radius * 0.34
        start_angle = t * 3.8
        end_angle = start_angle + math.pi * 1.35
        arc_col = imgui.get_color_u32((*colors["empty_arc"][:3], 0.85 if is_loading else 0.55))
        dl.path_clear()
        dl.path_arc_to((cx, arc_cy), arc_radius, start_angle, end_angle, 48)
        dl.path_stroke(arc_col, 0, 2.5)

        if not is_loading:
            warn_angle = -math.pi * 0.5 + math.sin(t * 1.6) * 0.08
            for i in range(3):
                a0 = warn_angle + i * (math.pi * 2 / 3)
                a1 = a0 + math.pi / 6
                x0 = cx + math.cos(a0) * arc_radius * 0.55
                y0 = arc_cy + math.sin(a0) * arc_radius * 0.55
                x1 = cx + math.cos(a1) * arc_radius * 0.55
                y1 = arc_cy + math.sin(a1) * arc_radius * 0.55
                warn_col = imgui.get_color_u32((*colors["empty_warning"][:3], 0.75))
                dl.add_line((x0, y0), (x1, y1), warn_col, 2.0)

        scan_y = pmin[1] + (0.5 + 0.5 * math.sin(t * 1.1)) * height
        for i in range(6):
            line_y = scan_y - i * 6
            if line_y < pmin[1]:
                continue
            alpha = max(0.0, 0.22 - i * 0.035)
            scan_col = imgui.get_color_u32((*colors["empty_scan"][:3], alpha))
            dl.add_line((pmin[0] + 8, line_y), (pmax[0] - 8, line_y), scan_col, 1.0)

        corner = 22
        margin = 14
        hud_col = imgui.get_color_u32((*colors["empty_dot"][:3], 0.55))
        corners = (
            (pmin[0] + margin, pmin[1] + margin, 1, 1),
            (pmax[0] - margin, pmin[1] + margin, -1, 1),
            (pmin[0] + margin, pmax[1] - margin, 1, -1),
            (pmax[0] - margin, pmax[1] - margin, -1, -1),
        )
        for hx, hy, dx, dy in corners:
            dl.add_line((hx, hy), (hx + corner * dx, hy), hud_col, 1.5)
            dl.add_line((hx, hy), (hx, hy + corner * dy), hud_col, 1.5)

    def _draw_model_list_empty_text(self, dl, pmin, pmax, is_loading: bool):
        colors = workspace_colors(get_theme())
        cx = (pmin[0] + pmax[0]) * 0.5
        cy = (pmin[1] + pmax[1]) * 0.52
        text_gap = 12

        if is_loading:
            line1 = _T("Loading model list...")
            line2 = _T("Please wait a moment.")
        else:
            line1 = _T("Model list unavailable.")
            line2 = _T("Click refresh to retry.")

        self.app.font_manager.push_h2_font(28)
        line1_size_px = imgui.get_font_size()
        line1_size = imgui.calc_text_size(line1)
        self.app.font_manager.pop_font()

        self.app.font_manager.push_h3_font(22)
        line2_size_px = imgui.get_font_size()
        line2_size = imgui.calc_text_size(line2)
        self.app.font_manager.pop_font()

        block_height = line1_size[1] + text_gap + line2_size[1]
        line1_pos = (cx - line1_size[0] * 0.5, cy - block_height * 0.5)
        line2_pos = (cx - line2_size[0] * 0.5, line1_pos[1] + line1_size[1] + text_gap)

        line1_col = imgui.get_color_u32(colors["empty_title"])
        line2_col = imgui.get_color_u32(colors["empty_detail"])
        dl.add_text(self.app.font_manager.medium_font, line1_size_px, line1_pos, line1_col, line1)
        dl.add_text(self.app.font_manager.medium_font, line2_size_px, line2_pos, line2_col, line2)

    def _model_menu_items(self):
        # Dropdown consumes this only while open, including the opening click.
        for name in self._model_pins.order(self.app.get_available_models(self.app.active_panel)):
            yield name, name

    def draw_clients(self):
        if self.app.active_panel == AIStudioPanelType.IMAGE_GENERATION:
            self.app._sync_debug_image_model()

        aw = imgui.get_content_region_avail()[0]
        spacing = imgui.get_style().item_spacing[0]
        channels = self.app.model_registry.get_image_channels(self.app.active_client)
        show_filter = bool(channels)

        # 渠道筛选按钮为与模型列表容器等高的圆形(仅图像模型且后端返回多渠道时显示)。
        trigger_h, _strokes = decorated_control_metrics()
        theme = get_theme()
        # Stroke layers are drawn inside the shared control rectangle.
        btn_d = trigger_h
        list_width = aw - (btn_d + spacing) if show_filter else aw
        items = self._model_menu_items()

        v = self.app.active_client
        changed, new_model = draw_generation_model_dropdown(
            self._model_dropdown, v, items, list_width,
        )
        model_rect = self._model_dropdown.trigger_rect
        if model_rect is not None:
            lo, hi = model_rect
            training_anchor(self.app, "generation.model", (*lo, hi[0] - lo[0], hi[1] - lo[1]))

        if changed:
            self.app.select_active_client(new_model)
        if self._model_dropdown.trigger_hovered:
            title = _T("Select a Generation Engine")
            tip = _T("Select an engine and enter its API details to use AI seamlessly in Blender. Note: This tool only connects to the service; generated content and fees are determined by the API provider.")
            AppHelperDraw.draw_tips_with_title(
                self.app,
                [tip],
                title,
                width=759,
                anchor=self._model_dropdown.trigger_rect,
                safe_rect=get_viewport_safe_rect(
                    self.app.screen_width,
                    self.app.screen_height,
                    self.app.screen_scale,
                    area_origin=False,
                ),
                preferred="BELOW",
                hover_key="generation_engine",
                hover_delay_ms=0.0,
            )

        # 渠道筛选按钮(独立容器，正方形 -> 圆形，与列表容器等高，宽度即预留宽度，右侧不留空)
        if show_filter:
            imgui.same_line()
            self.channel_filter_panel.draw_trigger_button(
                self.app.active_client,
                (btn_d, btn_d),
                anchor_to_trigger=False,
            )
