from __future__ import annotations

import math
from typing import TYPE_CHECKING

import bpy
from slimgui import imgui

from ...i18n import _T
from ..clients.wrapper import StudioWrapper
from ..core.common import PromptOption, WidgetName
from ..descriptors.base import WidgetDescriptor
from ..descriptors.images import AppHelperDraw
from ..descriptors.media_tool_ui import tool_tile_style
from ..gui.controls import Box, BoxStyle, IconButton, icon_button_style
from ..gui.material_symbols import material_icon
from ..gui.app.themes import get_theme
from ..gui.app.themes.const import _TRANSPARENT
from ..gui.texture import TexturePool
from ..gui.tooltip import hover_rect
from ..gui.widgets import DEFAULT_CHILD_FLAGS
from ..gui.window_bounds import get_viewport_safe_rect
from ..prompt_optimizer.catalog import mode_for_generation_category
from ..model_services import reverse, reverse_selector
from ...utils.camear_info import try_set_camera_orientation_reference

if TYPE_CHECKING:
    from .app import AIStudio
    from ..gui.app.themes import Theme
    from ..gui.controls import IconButtonStyle


_PROMPT_TOOL_CELL_SIZE = 88.0


def _calc_prompt_tool_columns(available_width: float, item_count: int, gap: float) -> int:
    if item_count <= 0:
        return 0
    fitting_columns = int((max(0.0, available_width) + gap) / (_PROMPT_TOOL_CELL_SIZE + gap))
    return max(1, min(item_count, fitting_columns))


def _icon_size_for_cell(cell: float, icon_name: str) -> tuple[float, float]:
    """按纹理宽高比在 cell 内居中缩放，与旧版 add_image 布局一致。"""
    tex = TexturePool.get_tex(TexturePool.get_tex_id(icon_name))
    if not tex or tex.width <= 0 or tex.height <= 0:
        return (0.0, 0.0)
    max_dim = float(max(tex.width, tex.height))
    return (cell * float(tex.width) / max_dim, cell * float(tex.height) / max_dim)


class WidgetHooks:
    def __init__(self, app: "AIStudio"):
        self.app = app
        self._optimizer_style_theme: Theme | None = None
        self._optimizer_style: IconButtonStyle | None = None

    def bind(self, widgets: list[WidgetDescriptor]) -> None:
        """把 per-widget 专属面板/tooltip 回调挂到对应 widget 上(按名分发,只在 bind 时判断)。

        逐帧调用是幂等的:add_custom_display_end 以回调对象为 key 去重,重复挂同一个绑定方法不会累积。
        业务逻辑(相机/灯光/反推、尺寸 tooltip)留在面板层(本类),不进入通用 widget;
        各 widget 的 display() 会在卡片内 call_custom_display_end 时回调到这里。
        """
        for widget in widgets:
            name = widget.widget_name
            if name == WidgetName.PROMPT:
                # Plain-text prompts (3D text-to-model) take no scene options,
                # but share the optimizer / clear header actions.
                if widget.ui_style.get("plain_text"):
                    widget.add_custom_display_end(self._draw_prompt_header_actions)
                else:
                    widget.add_custom_display_end(self._draw_prompt_tools)
            elif name == WidgetName.ASPECT_RATIO:
                widget.add_custom_display_end(self._draw_aspect_ratio_tooltip)
            elif name == WidgetName.RESOLUTION:
                widget.add_custom_display_end(self._draw_resolution_tooltip)
            elif name == WidgetName.OUTPUT_FORMAT:
                widget.add_custom_display_end(self._draw_output_format_tooltip)

    @staticmethod
    def _hover_safe_rect(app: "AIStudio"):
        return get_viewport_safe_rect(
            app.screen_width,
            app.screen_height,
            app.screen_scale,
            area_origin=False,
        )

    def _draw_prompt_tools(
        self,
        widget: WidgetDescriptor,
        wrapper: StudioWrapper,
        app: "AIStudio",
    ):
        # IMAGE_DRAG_PAYLOAD 接收：已在 StringDescriptor.display_content 紧贴 input_text_multiline 处理，
        # 这里不能重复 begin_drag_drop_target —— LastItem 在 token overlay 之后已经不再是 InputText。
        advanced_options = {
            PromptOption.CAMERA_INFO: {
                "icon": "prompt/camera",
                "title": "Active Camera",
                "tooltips": [
                    "Use current active camera info",
                    "E.g. focal length, DOF, aperture",
                    "(Optionally pick an active object as the camera subject, then input azimuth and pitch relative to it)",
                ],
            },
            PromptOption.LIGHT_INFO: {
                "icon": "prompt/light",
                "title": "Light Info",
                "tooltips": [
                    "Use scene light info",
                    "E.g. intensity (power), color",
                    "Type (point, spot)",
                ],
            },
            PromptOption.PROMPT_REVERSE: {
                "icon": "prompt/reverse",
                "title": "Prompt Reverse",
                "tooltips": [
                    reverse.billing_label(),
                    "Reverse-engineer the current viewport image",
                    "Append to the original prompt when finished. If the prompt has been edited, it will not be overwritten.",
                    "Click again to cancel pending insertion",
                    "Right-click to choose vision model",
                ],
            },
        }
        theme = get_theme()
        # Same tile as the reference tools below the prompt.
        tool_btn_style = tool_tile_style(widget.frame_rounding())
        imgui.push_style_var_y(imgui.StyleVar.FRAME_PADDING, 0)
        style = BoxStyle(widget.frame_rounding() * 0.5, theme.palette.surface)
        with Box(style, "##Inner"):
            options = list(advanced_options.items())
            gap = theme.spacing.item_spacing[0]
            columns = _calc_prompt_tool_columns(imgui.get_content_region_avail()[0], len(options), gap)
            start_pos = imgui.get_cursor_pos()
            vertical_padding = imgui.get_style().cell_padding[1]
            column_step = _PROMPT_TOOL_CELL_SIZE + gap
            row_step = _PROMPT_TOOL_CELL_SIZE + vertical_padding * 2
            for opt_index, (option, config) in enumerate(options):
                row = opt_index // columns
                col = opt_index % columns
                imgui.set_cursor_pos(
                    (
                        start_pos[0] + col * column_step,
                        start_pos[1] + vertical_padding + row * row_step,
                    )
                )
                imgui.push_id(f"##Image_{option}")
                img = config.get("icon")
                imgui.begin_group()
                imgui.set_next_item_allow_overlap()
                icon_w, icon_h = _icon_size_for_cell(_PROMPT_TOOL_CELL_SIZE, img)
                btn = IconButton(tool_btn_style, f"##{img}")
                if btn.size(_PROMPT_TOOL_CELL_SIZE, _PROMPT_TOOL_CELL_SIZE).icon_size(icon_w, icon_h).sound(option.value).render(img):
                    self._process_prompt_options(widget, wrapper, option, app)
                if (
                    option == PromptOption.PROMPT_REVERSE
                    and imgui.is_item_clicked(imgui.MouseButton.RIGHT)
                ):
                    reverse_selector.request(
                        app,
                        (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())),
                        description="Choose the visual model used for prompt reverse.",
                    )
                if imgui.is_item_hovered():
                    anchor = hover_rect(imgui.get_item_rect_min(), imgui.get_item_rect_max())
                    title = config.get("title")
                    tooltips = config.get("tooltips")
                    AppHelperDraw.draw_tips_with_title(
                        app,
                        tooltips,
                        title,
                        auto_width=True,
                        anchor=anchor,
                        safe_rect=self._hover_safe_rect(app),
                        preferred="BELOW",
                        hover_key=f"prompt_option:{option.value}",
                        hover_delay_ms=0.0,
                    )
                if option == PromptOption.PROMPT_REVERSE and wrapper.get_prompt_reverse_running(wrapper.model_name):
                    pmin = imgui.get_item_rect_min()
                    pmax = imgui.get_item_rect_max()
                    self._display_prompt_reverse_running_effect(pmin, pmax, imgui.get_window_draw_list())
                imgui.end_group()
                imgui.pop_id()
            rows = math.ceil(len(options) / columns) if columns else 0
            if rows:
                height = rows * row_step
                imgui.set_cursor_pos((start_pos[0], start_pos[1] + height))
                imgui.dummy((0, 0))
        imgui.pop_style_var(1)

        self._draw_prompt_header_actions(widget, wrapper, app)

    def _draw_prompt_header_actions(
        self,
        widget: WidgetDescriptor,
        wrapper: StudioWrapper,
        app: "AIStudio",
    ) -> None:
        """Right-aligned title-row actions: prompt optimizer, then clear all."""
        # The optimizer entry is limited to categories with a catalog; other
        # prompt owners only get the clear action.
        optimizer_mode = mode_for_generation_category(
            getattr(self.app.active_panel, "value", "")
        )
        theme = get_theme()
        style = imgui.get_style()
        wp = style.window_padding
        fp = style.frame_padding
        imgui.set_cursor_pos_y(fp[1] + style.item_spacing[1])
        # Transparent: the row sits over the card's "Prompt" title and the input's top border.
        imgui.begin_child("##Ovrerlay", (0, imgui.get_text_line_height_with_spacing()), imgui.ChildFlags.NONE,
                          imgui.WindowFlags.NO_BACKGROUND | imgui.WindowFlags.NO_SCROLLBAR)
        lh = imgui.get_text_line_height() * 0.75
        button_w = lh * 1.5
        gap = style.item_spacing[0]
        button_count = 2 if optimizer_mode is not None else 1
        actions_w = button_w * button_count + gap * (button_count - 1)
        imgui.invisible_button("##FakeButton", (-actions_w - wp[0], 1))
        if self._optimizer_style_theme is not theme:
            self._optimizer_style = icon_button_style(
                theme.controls.buttons.default.fill, theme.controls.buttons.default.label,
                rounding=theme.radius.control_inner,
            )
            self._optimizer_style_theme = theme
        if optimizer_mode is not None:
            imgui.same_line()
            switch_icon = material_icon("prompt_optimize")
            switch_w, switch_h = _icon_size_for_cell(lh * 1.3, switch_icon)
            switch_btn = IconButton(self._optimizer_style, "##Switcher")
            if switch_btn.size(button_w, lh * 1.3).icon_size(switch_w, switch_h).render(switch_icon):
                self.app.prompt_optimizer_ui.open_for(
                    self.app,
                    anchor_min=imgui.get_item_rect_min(),
                )
            if imgui.is_item_hovered():
                self._draw_header_action_tip(
                    _T("Prompt Optimization"), _T("Open the prompt optimization window"),
                    "prompt_optimization",
                )
        imgui.same_line()
        clear_icon = material_icon("delete")
        clear_w, clear_h = _icon_size_for_cell(lh * 1.3, clear_icon)
        has_text = bool(str(widget.value or ""))
        clear_btn = IconButton(self._optimizer_style, "##ClearPrompt")
        imgui.begin_disabled(not has_text)
        if clear_btn.size(button_w, lh * 1.3).icon_size(clear_w, clear_h).sound("delete").render(clear_icon):
            anchor = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
            app.clear_confirm.request(
                "prompt", _T("Clear all prompt text?"), anchor,
                lambda: self._clear_prompt_with_undo(widget, wrapper, app),
            )
        imgui.end_disabled()
        if imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
            self._draw_header_action_tip(
                _T("Clear Prompt"), _T("Delete all prompt text"), "prompt_clear_all",
            )
        imgui.end_child()

    @staticmethod
    def _clear_prompt_with_undo(widget: WidgetDescriptor, wrapper: StudioWrapper, app: AIStudio) -> None:
        before = str(widget.value or "")
        if not before:
            return
        client = app.client
        model_name = client.current_model_name
        panel = app.active_panel
        bindings = list(wrapper.get_asset_bindings())
        widget.replace_text("")

        def restore() -> None:
            # Undo only onto the same, still empty draft; never over newer text.
            if (str(widget.value or "") or app.client is not client
                    or client.current_model_name != model_name or app.active_panel != panel):
                app.push_warning_message(_T("Prompt changed; undo is no longer available"))
            else:
                for binding in bindings:
                    if wrapper.find_asset_binding(binding.source_kind, binding.source_id) is None:
                        wrapper.upsert_asset_binding(binding)
                widget.replace_text(before)
            app._tag_host_redraw()

        app.bubble_logger.push_action_message(_T("Prompt cleared"), _T("Undo"), restore)

    def _draw_header_action_tip(self, title: str, tip: str, hover_key: str) -> None:
        anchor = hover_rect(imgui.get_item_rect_min(), imgui.get_item_rect_max())
        AppHelperDraw.draw_tips_with_title(
            self.app,
            [tip],
            title,
            width=580,
            anchor=anchor,
            safe_rect=self._hover_safe_rect(self.app),
            preferred="BELOW",
            hover_key=hover_key,
            hover_delay_ms=0.0,
        )

    def _draw_aspect_ratio_tooltip(
        self,
        widget: WidgetDescriptor,
        wrapper: StudioWrapper,
        app: "AIStudio",
    ):
        if imgui.is_item_hovered():
            anchor = hover_rect(imgui.get_item_rect_min(), imgui.get_item_rect_max())
            title = _T("Aspect Ratio")
            tip = _T("Set the image size for the generated image.")
            AppHelperDraw.draw_tips_with_title(
                self.app,
                [tip],
                title,
                width=450,
                anchor=anchor,
                safe_rect=self._hover_safe_rect(self.app),
                preferred="BELOW",
                hover_key="aspect_ratio",
                hover_delay_ms=0.0,
            )

    def _draw_resolution_tooltip(
        self,
        widget: WidgetDescriptor,
        wrapper: StudioWrapper,
        app: "AIStudio",
    ):
        if imgui.is_item_hovered():
            anchor = hover_rect(imgui.get_item_rect_min(), imgui.get_item_rect_max())
            title = _T("Image Resolution")
            tip = _T("Set the resolution together with the aspect ratio. Higher resolutions require more generation time and resources.")
            AppHelperDraw.draw_tips_with_title(
                self.app,
                [tip],
                title,
                width=710,
                anchor=anchor,
                safe_rect=self._hover_safe_rect(self.app),
                preferred="BELOW",
                hover_key="resolution",
                hover_delay_ms=0.0,
            )

    def _draw_output_format_tooltip(
        self,
        widget: WidgetDescriptor,
        wrapper: StudioWrapper,
        app: "AIStudio",
    ):
        """The dropdown shows only the format ("png"); its name and effect are in the hover."""
        if imgui.is_item_hovered():
            anchor = hover_rect(imgui.get_item_rect_min(), imgui.get_item_rect_max())
            tip = _T("The file format of the generated image.")
            if "gif" in (widget.widget_def.get("options") or ()):
                tip = _T("The file format of the generated image. GIF has no aspect ratio; the model sets its size.")
            AppHelperDraw.draw_tips_with_title(
                self.app,
                [tip],
                _T("Output Format"),
                width=520,
                anchor=anchor,
                safe_rect=self._hover_safe_rect(self.app),
                preferred="BELOW",
                hover_key="output_format",
                hover_delay_ms=0.0,
            )

    def _display_prompt_reverse_running_effect(self, pmin, pmax, dl):
        cx = (pmin[0] + pmax[0]) * 0.5
        cy = (pmin[1] + pmax[1]) * 0.5
        radius = (pmax[0] - pmin[0]) * 0.35
        t = imgui.get_time()
        start_angle = t * 4.0
        end_angle = start_angle + math.pi * 1.5
        col = imgui.get_color_u32((1.0, 1.0, 1.0, 0.9))
        dl.path_clear()
        dl.path_arc_to((cx, cy), radius, start_angle, end_angle, 32)
        dl.path_stroke(col, 0, 3.0)

    def _process_prompt_options(
        self,
        widget: WidgetDescriptor,
        wrapper: StudioWrapper,
        option: PromptOption,
        app: "AIStudio",
    ):
        """点击事件"""
        if option == PromptOption.CAMERA_INFO:
            label_str_flag = option.value
            widget.value += label_str_flag
            try_set_camera_orientation_reference(self.app)
        if option == PromptOption.LIGHT_INFO:
            light_count = len([o for o in bpy.context.scene.objects if o.type == "LIGHT"])
            if light_count > 10:
                app.push_warning_message(_T("There are too many lights in the scene. The extra data may increase the risk of generation failure. Try using fewer lights."))
            label_str_flag = option.value
            widget.value += label_str_flag
        if option == PromptOption.PROMPT_REVERSE:
            self._submit_prompt_reverse(widget, wrapper, app)

    def _submit_prompt_reverse(
        self,
        widget: WidgetDescriptor,
        wrapper: StudioWrapper,
        app: "AIStudio",
    ) -> None:
        reverse.start_viewport(
            app,
            widget,
            selection_anchor=(
                tuple(imgui.get_item_rect_min()),
                tuple(imgui.get_item_rect_max()),
            ),
        )
