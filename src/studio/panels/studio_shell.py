from __future__ import annotations

import webbrowser
from typing import TYPE_CHECKING

from slimgui import imgui

from .types import AIStudioPanelType
from .utils import _T
from ..component.feedback_window import FEEDBACK_ICON
from ..gui.app.scale import GLOBAL_SCALE
from ..gui.app.style_scopes import push_frame_bg, push_shell_window
from ..gui.asset_drag import get_asset_drag
from ..gui.components.update_presentation import draw_update_dot
from ..gui.app.themes import get_theme
from ..gui.app.themes.const import _TRANSPARENT, _WHITE
from ..gui.app.themes.presentation import is_palette_theme, workspace_colors, workspace_navigation_fill
from ..gui.app.themes.scheme import state
from ..gui.app.themes.update_presentation import update_presentation_colors
from ..gui.controls import IconButton, IconButtonStyle
from ..gui.material_symbols import material_icon
from ..gui.paint import BoxStyle, draw_smooth_rect_filled, paint_box
from ..gui.panel_transition import PanelEntranceEdge, panel_entrance_state
from ..gui.panel_resize import draw_resize_edge_highlights
from ..gui.tooltip import (
    BLENDER_TOOLTIP_DELAY_MS,
    draw_item_tooltip,
)
from ..gui.window_bounds import get_viewport_safe_rect, tool_panel_layout
from ..profiler import scope_begin, scope_end
from ...utils import get_addon_version, get_pref, mark_preferences_changed
from ..training.observation import anchor as training_anchor
from ..training.observation import event as training_event

# 窗口标志每帧相同; 模块级一次拼好, 避免逐帧 IntFlag OR 运算。
_SHELL_WIN_FLAGS = (
    imgui.WindowFlags.NO_RESIZE
    | imgui.WindowFlags.NO_COLLAPSE
    | imgui.WindowFlags.NO_TITLE_BAR
    | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE
    | imgui.WindowFlags.NO_SCROLLBAR
    | imgui.WindowFlags.NO_SAVED_SETTINGS
    | imgui.WindowFlags.NO_MOVE
    # The shell is the base Studio surface.  A focus click must not raise
    # it above the deferred Picker/Pin overlay submitted after callbacks.
    | imgui.WindowFlags.NO_BRING_TO_FRONT_ON_FOCUS
)

if TYPE_CHECKING:
    from .app import AIStudio
    from ..gui.app.themes.base import Theme
    from ..gui.app.themes.scheme import StateColor

SIDE_BUTTON_CONFIG: dict[str, dict] = {
    AIStudioPanelType.IMAGE_GENERATION: {
        "icon": "generation/image",
        "tooltip": "Image Generator",
    },
    AIStudioPanelType.VIDEO_GENERATION: {
        "icon": "generation/video",
        "tooltip": "Video Generator",
    },
    AIStudioPanelType.MODEL_GENERATION: {
        "icon": "generation/model",
        "tooltip": "Model Generator",
    },
    AIStudioPanelType.SPLAT_GENERATION: {
        "icon": material_icon("splat"),
        "tooltip": "Gaussian Splat Generator",
    },
    AIStudioPanelType.AI_AGENT: {
        "icon": "generation/genesis",
        "tooltip": "Agent Mode",
    },
    AIStudioPanelType.THEME_GENERATION: {
        "icon": material_icon("arrange"),
        "tooltip": "Theme generation",
    },
    AIStudioPanelType.ENVIRONMENT_GENERATION: {
        "icon": material_icon("world_environment"),
        "tooltip": "Panoramic environment",
    },
    AIStudioPanelType.MATERIAL_GENERATION: {
        "icon": material_icon("material_generation"),
        # The Material Symbols glyph keeps padding the full-bleed generator icons lack.
        "icon_scale": 1.2,
        "tooltip": "Material Generator",
    },
    AIStudioPanelType.SETTINGS: {
        "icon": "navigation/settings",
        "tooltip": "Settings",
    },
    "welcome": {
        # Brand mark instead of the generic navigation glyph; the same packaged
        # texture leads the welcome page's product capsule.
        "icon": "brand/tripo-mark",
    },
    "customer_service": {
        # Keep the existing navigation styling and help-training anchor.
        "icon": material_icon("campaign"),
        "tooltip": "Announcement",
    },
    "recharge": {
        "icon": "account/buy",
        "tooltip": "Recharge",
    },
    "feedback": {
        "icon": FEEDBACK_ICON,
        "tooltip": "Send feedback",
    },
    "training": {
        "icon": material_icon("training"),
        "tooltip": "Training ground",
    },
}

GENERATION_SIDE_PANELS = (
    AIStudioPanelType.IMAGE_GENERATION,
    AIStudioPanelType.VIDEO_GENERATION,
    AIStudioPanelType.MODEL_GENERATION,
    AIStudioPanelType.MATERIAL_GENERATION,
    AIStudioPanelType.SPLAT_GENERATION,
    AIStudioPanelType.ENVIRONMENT_GENERATION,
)

# 悬停键每个导航按钮每帧都拼; 枚举 .value 会走 enum.property 描述符,
# 成员内容不变, 模块级预拼一次。
_NAV_HOVER_KEYS = {panel: f"studio_nav:{panel.value}" for panel in AIStudioPanelType}
_NAV_BUTTON_IDS = {panel: f"##Btn{panel}" for panel in AIStudioPanelType}
_TRAINING_NAV_KEYS = {
    AIStudioPanelType.IMAGE_GENERATION: "studio.mode.image",
    AIStudioPanelType.VIDEO_GENERATION: "studio.mode.video",
    AIStudioPanelType.MODEL_GENERATION: "studio.mode.model",
    AIStudioPanelType.SPLAT_GENERATION: "studio.mode.splat",
    AIStudioPanelType.AI_AGENT: "studio.mode.genesis",
    AIStudioPanelType.SETTINGS: "studio.entry.settings",
    AIStudioPanelType.THEME_GENERATION: "studio.mode.theme",
    AIStudioPanelType.ENVIRONMENT_GENERATION: "studio.mode.environment",
    AIStudioPanelType.MATERIAL_GENERATION: "studio.mode.material",
}

# Panels that accept dragged assets and action cards as references.
_DROP_TARGET_PANELS = frozenset((
    AIStudioPanelType.IMAGE_GENERATION,
    AIStudioPanelType.VIDEO_GENERATION,
    AIStudioPanelType.MODEL_GENERATION,
    AIStudioPanelType.SPLAT_GENERATION,
    AIStudioPanelType.AI_AGENT,
))

_WELCOME_ACTIVE_FILL = (0.0, 0.0, 0.0, 1.0)
# One stable StateColor so the nav style cache can key on its identity.
_WELCOME_NAV_FILL = state(_WELCOME_ACTIVE_FILL)
# Nav button / sidebar plate styles only depend on the theme and the stable
# nav fill object; build them once per theme instead of per button per frame.
_NAV_STYLE_CACHE: dict[tuple[int, bool], tuple["Theme", "StateColor", IconButtonStyle]] = {}
_SIDEBAR_PLATE_CACHE: list[tuple["Theme", BoxStyle]] = []
_NAV_DIVIDER_COLOR = (48 / 255, 48 / 255, 48 / 255, 1.0)
_NAV_DIVIDER_GAP_MULTIPLIER = 1.5

_STUDIO_SHELL_DEFAULT_WIDTH = 540.0
_STUDIO_SHELL_MIN_WIDTH = 400.0
_STUDIO_SHELL_MIN_HEIGHT = 500.0


class StudioShell:
    def __init__(self, app: "AIStudio"):
        self.app = app
        self._pref = get_pref()
        self._content_left_x = 0.0
        self._content_right_x = 0.0
        self._width = float(getattr(self._pref, "studio_left_panel_width", 0.0)) or _STUDIO_SHELL_DEFAULT_WIDTH
        self._min_width = _STUDIO_SHELL_MIN_WIDTH
        self._min_height = _STUDIO_SHELL_MIN_HEIGHT
        self._resize_highlight = (False, False, False, False)
        self._short_content_panel = None
        self._short_content_geometry = None
        self._short_content_at_bottom = False
        self.win_rect: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        # Left edge of the content beside the navigation column, where floating panels dock over the chat.
        self.content_left = 0.0
        app.panel_margins.margin_top = float(getattr(self._pref, "studio_panel_margin_top", 20.0))
        app.panel_margins.margin_bottom = float(getattr(self._pref, "studio_panel_margin_bottom", 20.0))

    def draw(self) -> None:
        # Theme production is temporarily hidden; leave an old selection usable.
        if self.app.active_panel == AIStudioPanelType.THEME_GENERATION:
            self.app.select_active_panel(AIStudioPanelType.AI_AGENT)
        if self.app.scene_mode and not self.app._local_reference_composer_only:
            self.win_rect = (0.0, 0.0, 0.0, 0.0)
            return
        margins = self.app.panel_margins
        win_x, win_y, win_w, win_h = tool_panel_layout(
            self.app,
            panel_width=self._width,
            margin_top=margins.margin_top,
            margin_bottom=margins.margin_bottom,
            min_height=self._min_height,
        )
        if win_w <= 0.0 or win_h <= 0.0:
            self.win_rect = (0.0, 0.0, 0.0, 0.0)
            return
        self._panel_align_bottom_y: float | None = None
        self._panel_content_bottom_y: float | None = None
        entrance = panel_entrance_state(self.app, PanelEntranceEdge.LEFT)
        win_x += entrance.offset[0]
        win_y += entrance.offset[1]
        imgui.set_next_window_pos((win_x, win_y), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((win_w, win_h), imgui.Cond.ALWAYS)
        flags = _SHELL_WIN_FLAGS

        imgui.push_style_var(
            imgui.StyleVar.ALPHA,
            imgui.get_style().alpha * entrance.alpha,
        )
        scope = push_shell_window()
        istyle = imgui.get_style()
        item_spacing = istyle.item_spacing

        imgui.begin("##AIStudioPanel", False, flags)

        wp = imgui.get_window_pos()
        ws = imgui.get_window_size()
        self.win_rect = (wp[0], wp[1], ws[0], ws[1])

        self._draw_resize_handles()

        self.app.draw_and_update_error_log()

        scope_begin("shell_left_nav")
        sidebar_w, sidebar_start_y = self._draw_left_nav(item_spacing)
        self.content_left = wp[0] + sidebar_w
        training_anchor(self.app, "studio.regions.navigation", (wp[0], wp[1] + sidebar_start_y, sidebar_w, max(1., ws[1] - sidebar_start_y)))
        scope_end()
        imgui.set_cursor_pos((sidebar_w, sidebar_start_y))
        scope_begin("shell_content")
        self._draw_content_area(istyle)
        training_anchor(self.app, "studio.regions.input", (wp[0] + sidebar_w, wp[1] + sidebar_start_y, max(1., ws[0] - sidebar_w), max(1., ws[1] - sidebar_start_y)))
        scope_end()

        # 高亮在内容之后绘制，避免被内容区的填充矩形覆盖（手柄交互仍在内容之前注册）。
        self._draw_resize_overlay()

        wp = imgui.get_window_pos()
        ws = imgui.get_window_size()
        self._shell_bottom_y = wp[1] + ws[1]
        pad_y = get_theme().spacing.window_padding[1]
        self._panel_content_bottom_y = self._shell_bottom_y - pad_y

        imgui.end()
        scope.pop()
        imgui.pop_style_var()

    def _draw_resize_handles(self) -> None:
        """注册右/上/下边缘拖拽手柄：右边改宽度（独立），上/下改共享上下边距（与历史面板共享高度）。

        仅处理交互并记录高亮状态；高亮的绘制延后到内容之后（见 _draw_resize_overlay），
        否则会被内容区的填充矩形覆盖。结束时恢复进入时的光标，避免内容丢失窗口内边距。
        """
        handle = 12.0
        entry_cursor = imgui.get_cursor_screen_pos()
        wp = imgui.get_window_pos()
        ws = imgui.get_window_size()
        wh, ww = ws[1], ws[0]
        io = imgui.get_io()

        edge_h = max(1.0, wh - handle * 2)
        edge_w = max(1.0, ww - handle * 2)
        highlight_right = False
        highlight_top = False
        highlight_bottom = False
        highlight_active = False

        def _draw_handle(name, rect_pos, rect_size, cursor, on_drag, *, edges: tuple[str, ...]):
            nonlocal highlight_right, highlight_top, highlight_bottom, highlight_active
            imgui.set_cursor_screen_pos(rect_pos)
            imgui.invisible_button(name, rect_size)
            hovered = imgui.is_item_hovered()
            active = imgui.is_item_active()
            if hovered or active:
                imgui.set_mouse_cursor(cursor)
                for edge in edges:
                    if edge == "right":
                        highlight_right = True
                    elif edge == "top":
                        highlight_top = True
                    elif edge == "bottom":
                        highlight_bottom = True
                if active:
                    highlight_active = True
            if active and imgui.is_mouse_dragging(imgui.MouseButton.LEFT):
                on_drag(io.mouse_delta)

        _draw_handle(
            "##StudioShellResizeR",
            (wp[0] + ww - handle, wp[1] + handle),
            (handle, edge_h),
            imgui.MouseCursor.RESIZE_EW,
            self._apply_right_resize,
            edges=("right",),
        )
        _draw_handle(
            "##StudioShellResizeT",
            (wp[0] + handle, wp[1]),
            (edge_w, handle),
            imgui.MouseCursor.RESIZE_NS,
            self._apply_top_resize,
            edges=("top",),
        )
        _draw_handle(
            "##StudioShellResizeB",
            (wp[0] + handle, wp[1] + wh - handle),
            (edge_w, handle),
            imgui.MouseCursor.RESIZE_NS,
            self._apply_bottom_resize,
            edges=("bottom",),
        )

        self._resize_highlight = (highlight_right, highlight_top, highlight_bottom, highlight_active)
        imgui.set_cursor_screen_pos(entry_cursor)

    def _draw_resize_overlay(self) -> None:
        """在内容之后绘制边缘高亮，使其浮于内容区填充之上。"""
        highlight_right, highlight_top, highlight_bottom, highlight_active = self._resize_highlight
        if not (highlight_right or highlight_top or highlight_bottom):
            return
        wp = imgui.get_window_pos()
        ws = imgui.get_window_size()
        draw_resize_edge_highlights(
            imgui.get_window_draw_list(),
            wp,
            ws[0],
            ws[1],
            right=highlight_right,
            top=highlight_top,
            bottom=highlight_bottom,
            active=highlight_active,
        )

    def _apply_right_resize(self, delta: tuple[float, float]) -> None:
        safe = get_viewport_safe_rect(
            self.app.screen_width,
            self.app.screen_height,
            self.app.screen_scale,
            area_origin=True,
        )
        # Begin at the visible edge, not an off-screen preferred width.
        current = self.win_rect[2] or self._width
        new_w = current + delta[0]
        max_w = min(self.app.screen_width * 0.6, safe.width, 1600.0)
        self._width = min(max_w, max(min(self._min_width, max_w), new_w))
        self._pref.studio_left_panel_width = self._width
        mark_preferences_changed()

    def _apply_top_resize(self, delta: tuple[float, float]) -> None:
        self.app.panel_margins.apply_top(self.app, delta[1], self._min_height)
        mark_preferences_changed()

    def _apply_bottom_resize(self, delta: tuple[float, float]) -> None:
        self.app.panel_margins.apply_bottom(self.app, delta[1], self._min_height)
        mark_preferences_changed()

    def _draw_left_nav(self, item_spacing: tuple[float, float]) -> tuple[float, float]:
        # On short hosts the icon-only rail uses normal 48px hit targets;
        # the independent child scrolls if even those cannot fit vertically.
        compact = imgui.get_window_size()[1] < 940.0 or imgui.get_window_size()[0] < 440.0
        sidebar_icon_px = 28 if compact else 40
        sidebar_fp = (10, 10) if compact else (18, 18)
        btn_size = (sidebar_icon_px + sidebar_fp[0] * 2, sidebar_icon_px + sidebar_fp[1] * 2)
        theme = get_theme()
        plate_pad = theme.spacing.child_item_spacing
        plate_size = (btn_size[0] + plate_pad[0] * 2, btn_size[1] + plate_pad[1] * 2)
        sidebar_w = plate_size[0] + theme.spacing.window_padding[0] * 2
        sidebar_plate_x = (sidebar_w - plate_size[0]) * 0.5
        sidebar_btn_x = sidebar_plate_x + plate_pad[0]

        outer_start_y = imgui.get_cursor_pos_y()
        imgui.set_cursor_pos((0.0, outer_start_y))
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0.0, 0.0))
        imgui.push_style_var(imgui.StyleVar.SCROLLBAR_SIZE, 4.0)
        imgui.begin_child("##StudioNavigationScroll", (sidebar_w, 0.0), imgui.ChildFlags.NONE)
        imgui.begin_group()
        sidebar_start_y = imgui.get_cursor_pos_y()
        panel_count = len(GENERATION_SIDE_PANELS) + 2
        divider_thickness = max(1.0, theme.spacing.divider_thickness)
        divider_gap = item_spacing[1] * _NAV_DIVIDER_GAP_MULTIPLIER
        generation_plate_h = (
            plate_pad[1] * 2
            + panel_count * btn_size[1]
            + len(GENERATION_SIDE_PANELS) * item_spacing[1]
            + divider_gap * 2
            + divider_thickness
        )
        self._draw_sidebar_plate(
            sidebar_plate_x,
            sidebar_start_y,
            (plate_size[0], generation_plate_h),
            "##GenerationNavPlate",
        )

        btn_y = sidebar_start_y + plate_pad[1]
        self._draw_welcome_button(
            sidebar_btn_x,
            btn_y,
            btn_size,
            sidebar_icon_px,
        )
        btn_y += btn_size[1] + item_spacing[1]

        self._draw_nav_button(
            AIStudioPanelType.AI_AGENT,
            sidebar_btn_x,
            btn_y,
            btn_size,
            sidebar_icon_px,
        )
        divider_y = btn_y + btn_size[1] + divider_gap
        self._draw_nav_divider(
            sidebar_btn_x,
            divider_y,
            btn_size[0],
            divider_thickness,
        )
        btn_y = divider_y + divider_thickness + divider_gap
        for subpanel in GENERATION_SIDE_PANELS:
            self._draw_nav_button(subpanel, sidebar_btn_x, btn_y, btn_size, sidebar_icon_px)
            btn_y += btn_size[1] + item_spacing[1]

        window_h = imgui.get_window_size()[1]
        window_padding_y = imgui.get_style().window_padding[1]
        bottom_gap = item_spacing[1]
        utility_plate_h, utility_button_offsets = self._sidebar_group_layout(
            btn_size,
            5,
            plate_pad,
            bottom_gap,
        )
        utility_plate_y = max(
            window_h - window_padding_y - utility_plate_h,
            sidebar_start_y + generation_plate_h + 40.0 + item_spacing[1] * 2.0,
        )
        self._draw_sidebar_plate(
            sidebar_plate_x,
            utility_plate_y,
            (plate_size[0], utility_plate_h),
            "##UtilityNavPlate",
        )

        self.app.font_manager.push_h5_font(12 * GLOBAL_SCALE)
        line_height = imgui.get_text_line_height_with_spacing()
        version_text = f"V{'.'.join(map(str, get_addon_version()))}"
        version_w = imgui.calc_text_size(version_text)[0]
        version_y = utility_plate_y - item_spacing[1] - line_height
        imgui.set_cursor_pos((sidebar_btn_x + (btn_size[0] - version_w) * 0.5, version_y))
        imgui.text(version_text)
        self.app.font_manager.pop_font()

        self._draw_recharge_button(
            sidebar_btn_x,
            utility_plate_y + utility_button_offsets[0],
            btn_size,
            sidebar_icon_px,
        )

        self._draw_customer_service_button(
            sidebar_btn_x,
            utility_plate_y + utility_button_offsets[1],
            btn_size,
            sidebar_icon_px,
        )

        self._draw_feedback_button(
            sidebar_btn_x,
            utility_plate_y + utility_button_offsets[2],
            btn_size,
            sidebar_icon_px,
        )

        self._draw_training_button(
            sidebar_btn_x,
            utility_plate_y + utility_button_offsets[3],
            btn_size,
            sidebar_icon_px,
        )

        self._draw_nav_button(
            AIStudioPanelType.SETTINGS,
            sidebar_btn_x,
            utility_plate_y + utility_button_offsets[4],
            btn_size,
            sidebar_icon_px,
        )

        imgui.end_group()
        # Reserve the painted bottom edge exactly once. Extra tail spacing
        # turns a fully fitting rail into an almost-full-height scrollbar.
        imgui.set_cursor_pos((0.0, utility_plate_y + utility_plate_h))
        imgui.dummy((1.0, 0.0))
        imgui.end_child()
        imgui.pop_style_var(2)
        return sidebar_w, outer_start_y

    @staticmethod
    def _sidebar_group_layout(
        button_size: tuple[float, float],
        count: int,
        padding: tuple[float, float],
        gap_y: float,
    ) -> tuple[float, tuple[float, ...]]:
        """Return a shared sidebar group's height and button Y offsets."""
        count = max(0, int(count))
        button_h = button_size[1]
        inner_gap = max(0.0, gap_y)
        group_h = padding[1] * 2.0 + button_h * count + inner_gap * max(0, count - 1)
        offsets = tuple(
            padding[1] + index * (button_h + inner_gap)
            for index in range(count)
        )
        return group_h, offsets

    def _draw_sidebar_plate(self, x: float, y: float, size: tuple[float, float], ident: str) -> None:
        wpos = imgui.get_window_pos()
        theme = get_theme()
        if _SIDEBAR_PLATE_CACHE and _SIDEBAR_PLATE_CACHE[0][0] is theme:
            style = _SIDEBAR_PLATE_CACHE[0][1]
        else:
            style = BoxStyle(
                theme.radius.control,
                fill=theme.palette.surface,
                strokes=((theme.palette.border, theme.spacing.divider_thickness),),
            )
            _SIDEBAR_PLATE_CACHE[:] = [(theme, style)]
        # This is a background, not a layout item. Frame.pop() adds a trailing
        # dummy after ItemSpacing and would extend the bottom beyond the rail.
        pmin = (wpos[0] + x, wpos[1] + y - imgui.get_scroll_y())
        paint_box(
            imgui.get_window_draw_list(), pmin,
            (pmin[0] + size[0], pmin[1] + size[1]), style, target="controls",
        )

    @staticmethod
    def _draw_nav_divider(x: float, y: float, width: float, thickness: float) -> None:
        window_pos = imgui.get_window_pos()
        pmin = (window_pos[0] + x, window_pos[1] + y - imgui.get_scroll_y())
        pmax = (pmin[0] + width, pmin[1] + thickness)
        imgui.get_window_draw_list().add_rect_filled(
            pmin,
            pmax,
            imgui.get_color_u32(workspace_colors(get_theme())["nav_divider"]),
        )

    def _resolve_nav_fill(self, key: AIStudioPanelType | str) -> "StateColor":
        theme = get_theme()
        nav = theme.skins.navigation
        if key == AIStudioPanelType.IMAGE_GENERATION:
            return workspace_navigation_fill(theme, "image")
        if key == AIStudioPanelType.VIDEO_GENERATION:
            return workspace_navigation_fill(theme, "video")
        if key == AIStudioPanelType.MODEL_GENERATION:
            return workspace_navigation_fill(theme, "model")
        if key == AIStudioPanelType.SPLAT_GENERATION:
            return workspace_navigation_fill(theme, "splat")
        if key == AIStudioPanelType.ENVIRONMENT_GENERATION:
            return workspace_navigation_fill(theme, "image")
        if key == AIStudioPanelType.MATERIAL_GENERATION:
            return workspace_navigation_fill(theme, "model")
        if key == AIStudioPanelType.THEME_GENERATION:
            return workspace_navigation_fill(theme, "genesis")
        if key == AIStudioPanelType.AI_AGENT:
            return workspace_navigation_fill(theme, "genesis")
        if key == AIStudioPanelType.SETTINGS:
            return nav.settings.fill
        if key == "welcome":
            return _WELCOME_NAV_FILL
        if key == "training":
            return nav.settings.fill
        if key == "recharge":
            return nav.settings.fill
        if key == "feedback":
            return nav.settings.fill
        if key == "customer_service":
            return nav.customer.fill
        raise KeyError(f"unknown navigation key: {key!r}")

    def _nav_button_style(self, active_fill: "StateColor", *, selected: bool = False) -> IconButtonStyle:
        theme = get_theme()
        key = (id(active_fill), selected)
        cached = _NAV_STYLE_CACHE.get(key)
        if cached is not None and cached[0] is theme and cached[1] is active_fill:
            return cached[2]
        nav_button = theme.controls.buttons.default
        border_col = nav_button.stroke.outer or _TRANSPARENT
        variant = is_palette_theme(theme)
        icon_normal = nav_button.label.normal if variant else (*_WHITE[:3], 0.5)
        icon_hover = theme.controls.buttons.selected.label.normal if variant else _WHITE
        strokes = ((border_col, nav_button.stroke.thickness),)
        rail = theme.skins.navigation.rail_selected
        if rail is not None:
            # The location is a foreground color on a neutral plate, so every
            # entry shares the plate and only the current one is lit.
            active_fill = rail.fill
            icon_hover = rail.label.normal if selected else theme.palette.text
            if selected and rail.stroke.outer:
                strokes = ((rail.stroke.outer, rail.stroke.thickness),)
        box = BoxStyle(
            rounding=theme.radius.control,
            fill=state(
                active_fill.normal if selected else nav_button.fill.normal,
                active_fill.hovered,
                active_fill.pressed,
            ),
            strokes=strokes,
        )
        icon_tint = state(icon_hover if selected else icon_normal, icon_hover, icon_hover)
        style = IconButtonStyle(box=box, icon_tint=icon_tint)
        if len(_NAV_STYLE_CACHE) >= 64:
            _NAV_STYLE_CACHE.clear()
        _NAV_STYLE_CACHE[key] = (theme, active_fill, style)
        return style

    def _draw_nav_button(
        self,
        subpanel: AIStudioPanelType,
        x: float,
        y: float,
        btn_size: tuple[float, float],
        icon_size: float,
    ) -> None:
        imgui.set_cursor_pos((x, y))
        selected = subpanel == self.app.active_panel
        if subpanel == AIStudioPanelType.SETTINGS:
            # Settings is a modal surface, not a fourth content panel.  Keep
            # the sidebar selection visible while the unified window is open.
            selected = self.app.settings_panel.unified_open
        config = SIDE_BUTTON_CONFIG[subpanel]
        icon = config["icon"]
        active_fill = self._resolve_nav_fill(subpanel)
        btn = IconButton(self._nav_button_style(active_fill, selected=selected), _NAV_BUTTON_IDS[subpanel])
        btn.size(*btn_size).icon_size(icon_size * config.get("icon_scale", 1.0)).sound("switch")
        if btn.render(icon):
            imgui.focus_item()
            if subpanel == AIStudioPanelType.SETTINGS:
                self.app.settings_panel.toggle_unified()
                training_event(self.app, "settings_opened")
            else:
                self.app.select_active_panel(subpanel)
                if self.app.active_panel == subpanel:
                    if subpanel == AIStudioPanelType.IMAGE_GENERATION:
                        training_event(self.app, "image_mode_opened")
                    elif subpanel == AIStudioPanelType.AI_AGENT:
                        training_event(self.app, "genesis_mode_opened")
        lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        training_anchor(self.app, _TRAINING_NAV_KEYS[subpanel], (*lo, hi[0] - lo[0], hi[1] - lo[1]))
        if subpanel in _DROP_TARGET_PANELS:
            get_asset_drag(self.app).register_panel_target(
                subpanel, imgui.get_item_rect_min(), imgui.get_item_rect_max(),
            )
            cards = getattr(self.app, "action_cards", None)
            if cards is not None:
                cards.register_panel_target(subpanel, imgui.get_item_rect_min(), imgui.get_item_rect_max())
        elif subpanel == AIStudioPanelType.MATERIAL_GENERATION:
            # Scene models only: hovering the button opens the panel so the drag can land on its model slot.
            get_asset_drag(self.app).register_panel_target(
                subpanel, imgui.get_item_rect_min(), imgui.get_item_rect_max(),
            )
        draw_item_tooltip(
            self.app,
            _T(config["tooltip"]),
            preferred="RIGHT",
            hover_key=_NAV_HOVER_KEYS[subpanel],
            hover_delay_ms=BLENDER_TOOLTIP_DELAY_MS,
        )

    def _draw_customer_service_button(
        self,
        x: float,
        y: float,
        btn_size: tuple[float, float],
        icon_size: float,
    ) -> None:
        imgui.set_cursor_pos((x, y))
        config = SIDE_BUTTON_CONFIG["customer_service"]
        icon = config["icon"]
        active_fill = self._resolve_nav_fill("customer_service")
        btn = IconButton(self._nav_button_style(active_fill), "##BtnCustomerService")
        btn.size(*btn_size).icon_size(icon_size).sound("switch")
        if btn.render(icon):
            self._open_customer_service()
            training_event(self.app, "help_opened")
        lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        if self.app.announcements_window.unread:
            # Unread announcements mark the entry like a pending update marks Settings.
            radius = max(3.0, (hi[0] - lo[0]) * .09)
            draw_update_dot(imgui.get_window_draw_list(), (hi[0] - radius * 1.8, lo[1] + radius * 1.8), radius,
                            update_presentation_colors(), get_theme().palette.surface)
        training_anchor(self.app, "studio.entry.help", (*lo, hi[0] - lo[0], hi[1] - lo[1]))
        draw_item_tooltip(
            self.app,
            _T(config["tooltip"]),
            preferred="RIGHT",
            hover_key="studio_nav:customer_service",
            hover_delay_ms=BLENDER_TOOLTIP_DELAY_MS,
        )

    def _draw_recharge_button(
        self,
        x: float,
        y: float,
        btn_size: tuple[float, float],
        icon_size: float,
    ) -> None:
        """Open the same Tripo recharge page exposed by Settings."""
        imgui.set_cursor_pos((x, y))
        config = SIDE_BUTTON_CONFIG["recharge"]
        btn = IconButton(
            self._nav_button_style(self._resolve_nav_fill("recharge")),
            "##BtnRecharge",
        )
        btn.size(*btn_size).icon_size(icon_size).sound("switch")
        if btn.render(config["icon"]):
            account = getattr(self.app, "state", None)
            opener = getattr(account, "open_tripo_recharge_page", None)
            if callable(opener):
                opener()
            training_event(self.app, "recharge_opened")
        lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        training_anchor(self.app, "studio.entry.recharge", (*lo, hi[0] - lo[0], hi[1] - lo[1]))
        draw_item_tooltip(
            self.app,
            _T(config["tooltip"]),
            preferred="RIGHT",
            hover_key="studio_nav:recharge",
            hover_delay_ms=BLENDER_TOOLTIP_DELAY_MS,
        )

    def _draw_feedback_button(
        self,
        x: float,
        y: float,
        btn_size: tuple[float, float],
        icon_size: float,
    ) -> None:
        imgui.set_cursor_pos((x, y))
        window = self.app.feedback_window
        config = SIDE_BUTTON_CONFIG["feedback"]
        btn = IconButton(
            self._nav_button_style(self._resolve_nav_fill("feedback"), selected=window.visible),
            "##BtnFeedback",
        )
        btn.size(*btn_size).icon_size(icon_size).sound("switch")
        if btn.render(config["icon"]):
            window.toggle()
        draw_item_tooltip(
            self.app,
            _T(config["tooltip"]),
            preferred="RIGHT",
            hover_key="studio_nav:feedback",
            hover_delay_ms=BLENDER_TOOLTIP_DELAY_MS,
        )

    def _draw_training_button(
        self,
        x: float,
        y: float,
        btn_size: tuple[float, float],
        icon_size: float,
    ) -> None:
        imgui.set_cursor_pos((x, y))
        center = self.app.training_center
        config = SIDE_BUTTON_CONFIG["training"]
        btn = IconButton(
            self._nav_button_style(self._resolve_nav_fill("training"), selected=center.visible),
            "##BtnTrainingCenter",
        )
        btn.size(*btn_size).icon_size(icon_size).sound("switch")
        if btn.render(config["icon"]):
            center.toggle()
            training_event(self.app, "training_entry_clicked")
        rect_min, rect_max = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        training_anchor(self.app, "studio.entry.training", (*rect_min, rect_max[0] - rect_min[0], rect_max[1] - rect_min[1]))
        draw_item_tooltip(
            self.app, _T(config["tooltip"]), preferred="RIGHT",
            hover_key="studio_nav:training", hover_delay_ms=BLENDER_TOOLTIP_DELAY_MS,
        )

    def _draw_welcome_button(
        self,
        x: float,
        y: float,
        btn_size: tuple[float, float],
        icon_size: float,
    ) -> None:
        imgui.set_cursor_pos((x, y))
        config = SIDE_BUTTON_CONFIG["welcome"]
        active_fill = self._resolve_nav_fill("welcome")
        is_open = self.app.welcome_hub.visible
        window_pos = imgui.get_window_pos()
        set_toggle_rect = getattr(self.app.welcome_hub, "set_toggle_button_rect", None)
        if callable(set_toggle_rect):
            set_toggle_rect((
                float(window_pos[0] + x),
                float(window_pos[1] + y - imgui.get_scroll_y()),
                float(btn_size[0]),
                float(btn_size[1]),
            ))
        btn = IconButton(
            self._nav_button_style(active_fill, selected=is_open),
            "##BtnWelcomeHub",
        )
        btn.size(*btn_size).icon_size(icon_size).sound("switch")
        if btn.render(config["icon"]):
            self.app.welcome_hub.toggle()
        draw_item_tooltip(
            self.app,
            _T("Close welcome page") if is_open else _T("Welcome page"),
            preferred="RIGHT",
            hover_key="studio_nav:welcome",
            hover_delay_ms=BLENDER_TOOLTIP_DELAY_MS,
        )

    def _open_customer_service(self) -> None:
        self.app.announcements_window.toggle()

    def _draw_content_area(self, istyle: "imgui.Style") -> None:
        imgui.begin_group()
        wx, wy = imgui.get_window_pos()
        ww, wh = imgui.get_window_size()
        cx = imgui.get_cursor_pos_x()

        lt = wx + cx, wy + 0
        rb = wx + ww, wy + wh
        theme = get_theme()
        col = imgui.get_color_u32(theme.palette.surface_raised)
        r = theme.radius.window + 4
        dl = imgui.get_window_draw_list()
        draw_smooth_rect_filled(
            dl,
            lt,
            rb,
            col,
            r,
            target="surfaces",
        )

        # 竖线:左侧导航列与内容区之间的接缝,贯穿全高。
        divider_col = imgui.get_color_u32(theme.palette.divider)
        dl.add_line(lt, (lt[0], rb[1]), divider_col, theme.spacing.divider_thickness)
        # 记录内容区横向范围(屏幕坐标),供子面板绘制水平分隔线对齐边缘。
        self._content_left_x = lt[0]
        self._content_right_x = rb[0]

        fp = istyle.frame_padding
        scope = push_frame_bg(_TRANSPARENT)
        imgui.push_style_var(imgui.StyleVar.FRAME_PADDING, theme.spacing.panel_padding)
        imgui.set_cursor_pos_x(cx + fp[0])
        imgui.begin_group()
        imgui.push_style_var(imgui.StyleVar.FRAME_PADDING, (0, 0))
        imgui.push_id("##RightInner")

        genesis = self.app.active_panel == AIStudioPanelType.AI_AGENT
        minimum_content_height = (
            self.app.agent_panel.minimum_workbench_height() if genesis else self._min_height
        )
        scroll_short_host = wh < minimum_content_height
        first_short_genesis = (
            scroll_short_host and genesis and self._short_content_panel != self.app.active_panel
        )
        self._short_content_panel = self.app.active_panel if scroll_short_host else None
        follow_short_bottom = first_short_genesis
        if scroll_short_host:
            imgui.begin_child("##ShortWorkbenchContent", (0.0, 0.0), imgui.ChildFlags.NONE)
            geometry = (*imgui.get_window_size(), minimum_content_height)
            # A resize updates ScrollMaxY before this window begins. Remember
            # the previous frame's bottom state instead of comparing the old
            # scroll offset to the new, larger scroll range.
            if genesis and geometry != self._short_content_geometry:
                follow_short_bottom |= self._short_content_at_bottom
            if not first_short_genesis and imgui.get_io().mouse_wheel:
                follow_short_bottom = False
            self._short_content_geometry = geometry
            self._short_content_at_bottom = (
                follow_short_bottom or imgui.get_scroll_max_y() - imgui.get_scroll_y() <= 2.0
            )
            # ContentSize alone changes the scrollbar, not the child layout's
            # available height. Give the actual page a minimum-height child so
            # message reservation and composer drawing see the same budget.
            imgui.begin_child(
                "##ShortWorkbenchPage", (0.0, minimum_content_height), imgui.ChildFlags.NONE,
                imgui.WindowFlags.NO_SCROLLBAR | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE,
            )
        else:
            self._short_content_geometry = None
            self._short_content_at_bottom = False
        imgui.begin_group()
        scope_begin("generation_panel")
        self.app.generation_panel.draw()
        scope_end()
        scope_begin("environment_panel")
        self.app.environment_panel.draw()
        scope_end()
        scope_begin("material_panel")
        self.app.material_panel.draw()
        scope_end()
        scope_begin("agent_panel")
        self.app.agent_panel.draw()
        scope_end()
        scope_begin("settings_panel")
        self.app.settings_panel.draw()
        scope_end()
        imgui.end_group()
        if scroll_short_host:
            imgui.end_child()
            if follow_short_bottom:
                # Reveal the input and send action on entry; subsequent frames
                # only follow geometry changes if the user was at the bottom.
                imgui.set_scroll_here_y(1.0)
            imgui.end_child()

        imgui.pop_id()
        imgui.pop_style_var(1)
        imgui.end_group()
        imgui.pop_style_var(1)
        scope.pop()

        imgui.end_group()
