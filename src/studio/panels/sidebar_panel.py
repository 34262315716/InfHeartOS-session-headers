from __future__ import annotations

from typing import TYPE_CHECKING

import bpy
from slimgui import imgui

from .utils import _T, _translation_state
from ..gui.app.themes import get_theme
from ..gui.app.themes.presentation import is_palette_theme
from ..gui.paint import BoxStyle, WidgetState, paint_box, stroke_layers
from ..gui.panel_transition import PanelEntranceEdge, panel_entrance_state
from ..gui.texture import TexturePool
from ..gui.tooltip import (
    BLENDER_TOOLTIP_DELAY_MS,
    HoverRect,
    clear_hover_delay,
    draw_text_tooltip,
)
from ..gui.widgets import CustomWidgets
from ..gui.window_bounds import get_viewport_safe_rect, get_workbench_panel_budget
from ..gui.asset_workshop_layout import asset_workshop_layout
from ..gui.asset_drag import get_asset_drag
from ..gui.scene_surfaces import scene_label
from ...logger import logger
from ...utils import get_pref
from ...utils.board_mode import check_board_mode, enabled_board_mode, disable_board_mode
from ...utils.color_calibration import color_calibration

if TYPE_CHECKING:
    from .app import AIStudio
    from ..gui.app.themes.base import Theme


_BUTTON_WIDTH = 78.0
_WINDOW_PADDING = (18.0, 20.0)
_BAR_GAP = 6.0
_GROUP_GAP = 16.0
_BAR_WIDTH = _BUTTON_WIDTH + _WINDOW_PADDING[0] * 2.0
# 窗口标志每帧相同; 模块级一次拼好, 避免逐帧 IntFlag OR 运算。
_SIDEBAR_WIN_FLAGS = (
    imgui.WindowFlags.NO_BACKGROUND
    | imgui.WindowFlags.NO_TITLE_BAR
    | imgui.WindowFlags.NO_MOVE
    | imgui.WindowFlags.NO_RESIZE
    | imgui.WindowFlags.NO_COLLAPSE
    | imgui.WindowFlags.NO_SAVED_SETTINGS
    | imgui.WindowFlags.NO_BRING_TO_FRONT_ON_FOCUS
    | imgui.WindowFlags.NO_NAV_FOCUS
)
_WHITE = (1.0, 1.0, 1.0, 1.0)
_DIVIDER = (1.0, 1.0, 1.0, 0.15)
# Literal keys keep the rail auditable without imports. Calibration, HDR and
# Cards must equal MATERIAL_ICONS["color_calibration" / "world_environment" /
# "card_pool"], which the windows they open also use in their headers.
_BUTTON_ICONS = (
    "material_symbols/view_in_ar",
    "material_symbols/grid_view",
    "material_symbols/invert_colors",
    "material_symbols/vrpano",
    "material_symbols/perm_media",
    "material_symbols/visibility",
    "material_symbols/hub",
    "material_symbols/dashboard_customize",
)
_SIDEBAR_ICON_RATIO = 0.56
# Icons only: names live in the hover tooltips, so no translation wraps or
# widens the rail. Buttons in a group are _BUTTON_SPACING apart; the modes and
# the tools are separated by a divider in a wider gap.
_BUTTON_SPACING = 12.0
_GROUP_DIVIDER_GAP = 28.0
# Heroes and Cards open the hero center and the card library. They follow the
# Display switches of the hero command bar and action cards, so hiding either
# surface there also removes its rail entry; the remaining entries close up.
_HERO_ENTRY, _CARD_ENTRY = 6, 7
_RAIL_ENTRIES = {
    (hero, cards): tuple(index for index in range(len(_BUTTON_ICONS))
                         if (hero or index != _HERO_ENTRY) and (cards or index != _CARD_ENTRY))
    for hero in (False, True) for cards in (False, True)
}
_TOOLTIP_KEYS = (
    "right_sidebar:mode:0",
    "right_sidebar:mode:1",
    "right_sidebar:color_calibration",
    "right_sidebar:hdr",
    "right_sidebar:generation_history",
    "right_sidebar:layers",
    "right_sidebar:roles",
    "right_sidebar:workflows",
)
# One tooltip title per button, in _BUTTON_ICONS order.
_SIDEBAR_TEXT_KEYS = (
    "Sandbox",
    "Canvas",
    "Color Calibration",
    "HDR",
    # Named after the window it opens, so it is not mistaken for the top row's
    # asset panel (Asset Craft Bench).
    "Asset Library",
    "Viewport display",
    "Heroes",
    "Cards",
)
_SIDEBAR_TEXT_CACHE: dict[tuple[str, bool], tuple[str, ...]] = {}
_WORKSHOP_TEXT_KEYS = ("Asset Workshop", "Model refinement", "Scene conversion", "Workshop", "Refine", "Scene")
_WORKSHOP_TEXT_CACHE: dict[tuple[str, bool], tuple[str, ...]] = {}
_WORKSHOP_ICONS = ("generation/model", "navigation/workflows")


def _sidebar_icon_tint() -> int:
    """Return the compatibility tint with the active ImGui alpha applied."""
    return imgui.get_color_u32(_WHITE)


def _sidebar_texts() -> tuple[str, ...]:
    """Resolve all stable labels once per Blender translation state."""
    translation_key = _translation_state()
    cached = _SIDEBAR_TEXT_CACHE.get(translation_key)
    if cached is not None:
        return cached
    translated = tuple(_T(value) for value in _SIDEBAR_TEXT_KEYS)
    if len(_SIDEBAR_TEXT_CACHE) >= 8:
        _SIDEBAR_TEXT_CACHE.clear()
    _SIDEBAR_TEXT_CACHE[translation_key] = translated
    return translated


def _workshop_texts() -> tuple[str, ...]:
    translation_key = _translation_state()
    cached = _WORKSHOP_TEXT_CACHE.get(translation_key)
    if cached is not None:
        return cached
    translated = tuple(_T(value) for value in _WORKSHOP_TEXT_KEYS)
    if len(_WORKSHOP_TEXT_CACHE) >= 8:
        _WORKSHOP_TEXT_CACHE.clear()
    _WORKSHOP_TEXT_CACHE[translation_key] = translated
    return translated


class SidebarPanel:
    scene_content_inset = _BAR_WIDTH + _BAR_GAP

    def __init__(self, app: "AIStudio"):
        self.app = app
        self.win_rect: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
        self._theme_key = 0
        self._theme_ref = None
        self._plate_box = self._default_box = self._selected_box = None
        self._caption_box = None
        self._packed_color_key: tuple[int, float] | None = None
        self._packed_icon_tint = 0
        self._packed_selected_icon_tint = 0
        self._packed_divider = 0
        self._packed_text = 0
        self._packed_selected_text = 0
        self._selected_ink = (1.0, 1.0, 1.0, 1.0)
        self._icon_cache: dict[str, tuple[int, object, float, float]] = {}
        self._tooltip_button = -1
        self._pref = get_pref()
        self._layout_key: tuple[float, tuple[int, ...]] | None = None
        self._layout_offsets: tuple[float, ...] = ()
        self._layout_bar_height = 0.0
        self._workshop_expanded = True
        self.workshop_rects: dict[str, tuple[float, float, float, float]] = {}
        self.workshop_header_rect = None
        self.group_rects = ()
        self._workshop_hover_started = None
        self.display_rect = None
        self.button_rects: dict[int, tuple[float, float, float, float]] = {}

    def _resolve_theme(self, theme: "Theme") -> None:
        if self._theme_ref is theme:
            return
        self._theme_ref, self._theme_key = theme, id(theme)
        palette = theme.palette
        nav_button = theme.controls.buttons.default
        # Use the left navigation's surface, control radius and button stroke;
        # the inset dark rim separates this floating rail from the viewport.
        self._plate_box = BoxStyle(theme.radius.control, fill=palette.surface,
                                  strokes=((palette.border, theme.spacing.divider_thickness),))
        self._caption_box = BoxStyle(theme.radius.control, fill=palette.surface_raised,
                                    strokes=((palette.border, theme.spacing.divider_thickness),))
        strokes = ((nav_button.stroke.outer, nav_button.stroke.thickness),) if nav_button.stroke.outer else ()
        self._default_box = BoxStyle(theme.radius.control, nav_button.fill, strokes)
        rail = theme.skins.navigation.rail_selected
        if rail is None:
            self._selected_box = BoxStyle(theme.radius.control, theme.controls.buttons.selected.fill, strokes)
            self._selected_ink = theme.controls.buttons.selected.label.normal
        else:
            self._selected_box = BoxStyle(theme.radius.control, rail.fill, stroke_layers(rail.stroke) or strokes)
            self._selected_ink = rail.label.normal
        self._packed_color_key = None

    def _resolve_packed_colors(self, effective_alpha: float, theme: "Theme") -> None:
        cache_key = (self._theme_key, effective_alpha)
        if self._packed_color_key == cache_key:
            return
        variant = is_palette_theme(theme)
        rail = theme.skins.navigation.rail_selected
        self._packed_icon_tint = imgui.get_color_u32(
            theme.controls.buttons.default.label.normal if variant else _WHITE)
        self._packed_selected_icon_tint = imgui.get_color_u32(
            rail.label.normal if rail is not None
            else theme.controls.buttons.selected.label.normal if variant else _WHITE)
        self._packed_divider = imgui.get_color_u32(theme.palette.divider if variant else _DIVIDER)
        self._packed_text = imgui.get_color_u32(imgui.get_style_color_vec4(imgui.Col.TEXT))
        # The current item's caption follows its glyph when the theme marks
        # the location with a foreground color instead of a filled plate.
        self._packed_selected_text = (self._packed_selected_icon_tint if rail is not None
                                      else self._packed_text)
        self._packed_color_key = cache_key

    def _resolve_icon(
        self,
        icon_name: str,
        size: float,
    ) -> tuple[int, float, float]:
        cached = self._icon_cache.get(icon_name)
        if cached is None or cached[1] is TexturePool._placeholder_tex:
            icon = TexturePool.get_tex_id(icon_name)
            tex = TexturePool.get_tex(icon)
            if tex is None:
                return icon, size, size
            # Cache source dimensions: the same glyph appears in several sizes.
            cached = (icon, tex, float(tex.width), float(tex.height))
            self._icon_cache[icon_name] = cached
        scale = max(0.0, size) / max(cached[2], cached[3], 1.0)
        return cached[0], cached[2] * scale, cached[3] * scale

    def _resolve_layout(
        self,
        button_width: float,
        entries: tuple[int, ...],
    ) -> tuple[tuple[float, ...], float]:
        """Offsets follow ``entries``, the visible button indices in rail order."""
        key = (button_width, entries)
        if self._layout_key == key:
            return self._layout_offsets, self._layout_bar_height
        step = button_width + _BUTTON_SPACING
        offsets = [0.0]
        for previous in entries[:-1]:
            # The two viewport modes end the first group.
            offsets.append(offsets[-1] + step + (_GROUP_DIVIDER_GAP - _BUTTON_SPACING) * (previous == 1))
        self._layout_key = key
        self._layout_offsets = tuple(offsets)
        self._layout_bar_height = offsets[-1] + button_width + _WINDOW_PADDING[1] * 2.0
        return self._layout_offsets, self._layout_bar_height

    def _visible_entries(self) -> tuple[int, ...]:
        """Button indices to draw; Heroes and Cards follow their Display switches."""
        config = self.app.agent_panel.service.config
        return _RAIL_ENTRIES[(bool(config.role_bar_floating()["visible"]),
                              bool(config.action_card_settings()["enabled"]))]

    def _activate_button(self, index: int) -> None:
        if 0 <= index <= 3:
            # Shading changes can free Blender's active framebuffer. Finish the
            # current draw before mutating viewport, scene or preference RNA.
            self.app.schedule_action(lambda context: self._apply_viewport_action(index, context))
        elif index == 4:
            self.app.settings_panel.toggle_history()
        elif index == 5:
            self.app.viewport_display.toggle(self.display_rect)
        elif index == 6:
            tab = "roles"
            window = self.app.role_window
            if window.open and window.active_tab == tab:
                window.close()
            else:
                window.request_open(tab)
        else:
            self.app.card_workspace.toggle_library()

    def _apply_viewport_action(self, index: int, context: bpy.types.Context | None) -> None:
        if context is None or self.app.should_exit() or self.app.is_closed():
            return
        try:
            if not self.app.is_owned_context(context):
                return
            window, area, region = context.window, context.area, context.region
        except (AttributeError, ReferenceError, RuntimeError):
            # Closing/replacing the host before its TIMER cancels this action.
            return
        # The modal may run over another editor. Resolve operators and the
        # scene from its current Studio host, not the click's cached context.
        with bpy.context.temp_override(window=window, area=area, region=region):
            if index == 0:
                disable_board_mode(bpy.context)
            elif index == 1:
                enabled_board_mode(bpy.context)
            elif index == 2:
                try:
                    color_calibration(bpy.context.scene)
                    self.app.push_success_message("Color calibration completed")
                except Exception:
                    logger.exception("Color calibration failed")
                    self.app.push_error_message("Color calibration failed")
            elif index == 3:
                self._pref.show_world_env_panel = not self._pref.show_world_env_panel

    def _draw_workshop(self, origin, button_width, unit, draw_list, theme, compact_rail):
        """Draw the lower drag-sensitive asset workshop group.

        Dropping only opens the corresponding workbench through the frozen
        drag action session.  It never submits a generation request here.
        """
        self.workshop_rects = {}
        texts = _workshop_texts()
        layout = asset_workshop_layout(origin, button_width,
                                       divider_offset=0.0, compact=compact_rail,
                                       expanded=self._workshop_expanded, unit=unit,
                                       text_height=imgui.get_text_line_height())
        self.workshop_header_rect = layout.header
        header_x, header_y, header_w, header_h = layout.header
        header_lo, header_hi = (header_x, header_y), (header_x + header_w, header_y + header_h)
        imgui.set_cursor_screen_pos(header_lo)
        clicked = CustomWidgets.invisible_button("##RightSidebarWorkshopHeader", (header_w, header_h))
        hovered = imgui.is_item_hovered()
        paint_box(draw_list, header_lo, header_hi, self._selected_box if self._workshop_expanded else self._default_box,
                  WidgetState(hovered=hovered, active=hovered), target="controls")
        # Match the neighbouring sidebar labels (draw_list.add_text uses the
        # active ImGui font size) instead of maintaining a second hard-coded
        # text scale for the workshop group.
        workshop_label_size = imgui.get_font_size() / max(unit, 0.01)
        scene_label(draw_list, (header_x + 6 * unit, header_y), (header_x + header_w - 6 * unit, header_y + header_h),
                    texts[3], unit=unit, size=workshop_label_size,
                    color=(self._selected_ink
                           if self._workshop_expanded and is_palette_theme(theme)
                           else theme.palette.text), align=(.5, .5))
        if hovered:
            draw_text_tooltip(self.app, texts[0], anchor=HoverRect(header_lo, header_hi), preferred="LEFT",
                              hover_key="right_sidebar:asset_workshop", hover_delay_ms=BLENDER_TOOLTIP_DELAY_MS,
                              hovered=True, auto_width=True)
        controller = get_asset_drag(self.app)
        session = getattr(controller, "action_session", None)
        if clicked:
            self._workshop_expanded = not self._workshop_expanded
        if hovered and controller.payload is not None and not self._workshop_expanded:
            if self._workshop_hover_started is None:
                self._workshop_hover_started = imgui.get_time()
            elif imgui.get_time() - self._workshop_hover_started >= .5:
                self._workshop_expanded = True
        else:
            self._workshop_hover_started = None
        for action_id, label, short_label, icon_name, rect in zip(
                ("refine_model", "image_to_scene"), texts[1:3], texts[4:6], _WORKSHOP_ICONS, layout.cards):
            x, y, width, height = rect
            lo, hi = (x, y), (x + width, y + height)
            self.workshop_rects[action_id] = (x, y, width, height)
            imgui.set_cursor_screen_pos(lo)
            clicked_card = CustomWidgets.invisible_button(
                "##RightSidebarWorkshop:" + action_id,
                (width, height),
                sound_key="switch",
            )
            if clicked_card and action_id == "refine_model":
                self.app.schedule_action(lambda _context: self.app.card_workspace.open_card_intent("preserve_refine"))
            hovered = imgui.is_item_hovered()
            if not compact_rail:
                paint_box(draw_list, (x - 6.0, y - 6.0),
                          (x + width + 6.0, hi[1]), self._caption_box, target="controls")
            face_lo, face_hi = lo, (x + width, y + width)
            paint_box(draw_list, face_lo, face_hi, self._default_box,
                      WidgetState(hovered=hovered, active=imgui.is_item_active() and hovered), target="controls")
            # The cube fills its texture; the workflow glyph includes padding
            # (281/512 visible height). Match their visible height, not canvas size.
            icon_size = width * (281.0 / 504.0) if action_id == "refine_model" else width
            icon, icon_width, icon_height = self._resolve_icon(icon_name, icon_size)
            icon_min = (x + (width - icon_width) * .5, y + (width - icon_height) * .5)
            draw_list.add_image(icon, icon_min,
                                (icon_min[0] + icon_width, icon_min[1] + icon_height),
                                col=self._packed_icon_tint)
            if not compact_rail:
                text_width = imgui.calc_text_size(short_label)[0]
                draw_list.add_text((x + (width - text_width) * .5, y + width + 12.0),
                                   self._packed_text, short_label)
            enabled = bool(session is not None and session.active and session.accepts(action_id))
            if action_id == "refine_model":
                label = _T("Shape-preserving refinement")
            reason = session.unavailable_reason(action_id) if session is not None else "Drop an asset here"
            controller.register_target("sidebar-workshop:" + action_id, lo, hi, _T(reason),
                                       lambda _payload, s=session, a=action_id: bool(s and s.execute(a)),
                                       accepts=enabled, priority=42)
            if hovered:
                draw_text_tooltip(self.app, label if session is None else label + "\n" + _T(reason), anchor=HoverRect(lo, hi), preferred="LEFT",
                                  hover_key="right_sidebar:workshop:" + action_id,
                                  hover_delay_ms=BLENDER_TOOLTIP_DELAY_MS, hovered=True, auto_width=True)
        return layout.height

    def _draw_tooltip_for_rect(
        self,
        index: int,
        rect_min: tuple[float, float],
        rect_max: tuple[float, float],
        texts: tuple[str, ...],
    ) -> None:
        if index >= len(_TOOLTIP_KEYS):
            return
        title = texts[index]
        # Calibration acts on click; say what it resets instead of implying settings.
        tips = (_T("Reset color management: sRGB, Standard view, no look, exposure 0, gamma 1"),) if index == 2 else ()
        draw_text_tooltip(
            self.app,
            title,
            tips,
            anchor=HoverRect(rect_min, rect_max),
            preferred="LEFT",
            hover_key=_TOOLTIP_KEYS[index],
            hover_delay_ms=BLENDER_TOOLTIP_DELAY_MS,
            hovered=True,
            auto_width=True,
        )

    def draw(self):
        """Draw the compact toolbar immediately left of the history panel."""
        self.workshop_rects = {}
        self.button_rects = {}
        self.workshop_header_rect = None
        self.group_rects = ()
        history_rect = self.app.history_panel.window_rect
        if history_rect is None:
            self.win_rect = (0.0, 0.0, 0.0, 0.0)
            return
        budget = get_workbench_panel_budget(self.app)
        if budget.sidebar_width <= 0.0:
            self.win_rect = (0.0, 0.0, 0.0, 0.0)
            return
        bar_width = max(1.0, min(_BAR_WIDTH, budget.sidebar_width - _BAR_GAP))
        button_width = min(_BUTTON_WIDTH, max(1.0, bar_width - 16.0))
        pad_x = (bar_width - button_width) * 0.5
        history_x, history_y, _, _ = history_rect
        bar_x = history_x - bar_width - _BAR_GAP
        bar_y = history_y

        theme = get_theme()
        self._resolve_theme(theme)
        entrance = panel_entrance_state(self.app, PanelEntranceEdge.RIGHT)
        effective_alpha = imgui.get_style().alpha * entrance.alpha
        texts = _sidebar_texts()
        board_mode = check_board_mode(self.app.context)
        entries = self._visible_entries()
        offsets, bar_height = self._resolve_layout(button_width, entries)
        tools_height = bar_height
        # Refinement is available as a card; scene construction remains in
        # contextual actions. Do not duplicate both in a permanent workshop.
        content_height = tools_height
        bar_height = content_height
        safe = get_viewport_safe_rect(self.app.screen_width, self.app.screen_height, self.app.screen_scale)
        bar_height = min(bar_height, max(1.0, safe.y_max - bar_y))
        bar_x = max(safe.x_min, bar_x)
        flags = _SIDEBAR_WIN_FLAGS
        imgui.set_next_window_pos((bar_x, bar_y), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((bar_width, bar_height), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.ALPHA, effective_alpha)
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0.0)
        # The hand-drawn rail already budgets _WINDOW_PADDING on both ends.
        # ImGui's inherited padding would add a second bottom margin and a
        # spurious scrollbar even when every button fits.
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0.0, 0.0))
        imgui.push_style_var(imgui.StyleVar.SCROLLBAR_SIZE, 4.0)
        window_begun = False
        try:
            # Packed icon/text colors must include this frame's entrance alpha.
            self._resolve_packed_colors(effective_alpha, theme)
            imgui.begin("##RightSideBar", False, flags)
            window_begun = True
            window_pos = imgui.get_window_pos()
            window_size = imgui.get_window_size()
            self.win_rect = (
                float(window_pos[0]),
                float(window_pos[1]),
                float(window_size[0]),
                float(window_size[1]),
            )
            origin = (
                window_pos[0] + pad_x,
                window_pos[1] + _WINDOW_PADDING[1] - imgui.get_scroll_y(),
            )
            draw_list = imgui.get_window_draw_list()
            content_y = window_pos[1] - imgui.get_scroll_y()
            self.group_rects = (
                (window_pos[0], content_y, window_size[0], tools_height),
            )
            for x, y, width, height in self.group_rects:
                paint_box(draw_list, (x, y), (x + width, y + height),
                          self._plate_box, target="controls")
            role_window = self.app.role_window
            selected = (
                not board_mode,
                board_mode,
                False,
                bool(self._pref.show_world_env_panel),
                bool(self.app.settings_panel._history_window.visible),
                bool(self.app.viewport_display.open),
                bool(role_window.open and role_window.active_tab == "roles"),
                bool(self.app.card_workspace.ui is not None and self.app.card_workspace.ui.visible),
            )
            clicked_index = -1
            hovered_tooltip = -1
            for offset, index in zip(offsets, entries):
                icon_name = _BUTTON_ICONS[index]
                rect_min = (origin[0], origin[1] + offset)
                rect_max = (origin[0] + button_width, rect_min[1] + button_width)
                self.button_rects[index] = (*rect_min, button_width, button_width)
                if index == 5:
                    self.display_rect = (*rect_min, button_width, button_width)
                imgui.set_cursor_screen_pos(rect_min)
                clicked = CustomWidgets.invisible_button(
                    f"##RightSidebarButton{index}",
                    (button_width, button_width),
                    sound_key="switch",
                )
                hovered = imgui.is_item_hovered()
                active = imgui.is_item_active()
                paint_box(
                    draw_list,
                    rect_min,
                    rect_max,
                    self._selected_box if selected[index] else self._default_box,
                    WidgetState(hovered=hovered, active=active and hovered),
                    target="controls",
                )
                icon, icon_width, icon_height = self._resolve_icon(icon_name, button_width * _SIDEBAR_ICON_RATIO)
                icon_min = (
                    rect_min[0] + (button_width - icon_width) * 0.5,
                    rect_min[1] + (button_width - icon_height) * 0.5,
                )
                draw_list.add_image(
                    icon,
                    icon_min,
                    (icon_min[0] + icon_width, icon_min[1] + icon_height),
                    col=self._packed_selected_icon_tint if selected[index] else self._packed_icon_tint,
                )
                if hovered:
                    hovered_tooltip = index if index < len(_TOOLTIP_KEYS) else -1
                    self._draw_tooltip_for_rect(index, rect_min, rect_max, texts)
                if clicked:
                    clicked_index = index

            if hovered_tooltip != self._tooltip_button:
                if self._tooltip_button >= 0:
                    clear_hover_delay(self.app, _TOOLTIP_KEYS[self._tooltip_button])
                self._tooltip_button = hovered_tooltip

            if clicked_index >= 0:
                self._activate_button(clicked_index)

            if len(offsets) > 2:
                divider_y = origin[1] + offsets[1] + button_width + _GROUP_DIVIDER_GAP * 0.5
                draw_list.add_line(
                    (origin[0] + button_width * 0.1, divider_y),
                    (origin[0] + button_width * 0.9, divider_y),
                    self._packed_divider,
                    1.5,
                )
            # Custom drawing must advertise its full content extent to ImGui.
            imgui.set_cursor_pos((0.0, content_height))
            imgui.dummy((1.0, 0.0))
        finally:
            if window_begun:
                imgui.end()
            imgui.pop_style_var(4)
