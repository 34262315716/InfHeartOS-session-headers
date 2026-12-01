from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import bpy

from ..gui.display_scale import ui_unit

from ..gui.app.animation import Easing, Tween
from ..gui.app.renderer import imgui
from ..gui.app.themes import get_theme
from ..gui.app.themes.base import Theme
from ..gui.app.themes.const import _TRANSPARENT
from ..gui.app.themes.presentation import is_palette_theme
from ..gui.paint import draw_circle_filled
from ..gui.texture import TexturePool
from ..gui.tooltip import draw_text_tooltip, place_hover_overlay
from ..gui.components.floating_panel import draw_menu_slider_row, menu_slider_row_size
from ..gui.material_symbols import material_icon
from ..gui.paint import draw_smooth_rect_filled
from ..gui.os_header_layout import HEADER_MIN_LANE_WIDTH, header_unit, os_header_layout
from ..gui.overlay_manager import OverlayLevel
from ..gui.feedback_policy import focus_enabled, set_focus_enabled
from ..gui.scene_surfaces import (CONTROL_LABEL_SIZE, control_icon_button, control_label_extent,
                                  draw_framed_surface, scene_button)
from ..gui.widgets import CustomWidgets
from ..gui.window_bounds import clamp_pos, get_header_content_rect, get_scene_content_rect, get_viewport_safe_rect
from ...i18n import _T
from ...utils import get_pref, handle_screen, mark_preferences_changed
from ...utils.board_mode import is_board_view
from ...utils.canvas_type import is_board_placeholder

_TOOL_BAR_DRAG_THRESHOLD = 4.0
_TOOL_BAR_SELECTION_GAP = 48.0
_TOOL_BAR_GAP_MIN = 12.0
_TOOL_BAR_GAP_MAX = 240.0
_TOOL_BAR_PLACEMENT_POPUP = "##ToolbarPlacement"
_TOOL_BAR_OVERFLOW_POPUP = "##ToolbarOverflow"
_TOOL_BAR_MATCH_SIZE_POPUP = "##ToolbarMatchSize"
_TOOL_BAR_COLLAPSE_ANIM_DURATION = 0.22
_TOOL_BAR_DRAG_ICON = "tools/align/drag_handle"
_TOOL_BAR_ITEM_GAP = 6.0
_TOOL_BAR_THEME_SOURCE: Theme | None = None
_TOOL_BAR_THEME_CACHE: "ToolBarTheme | None" = None
# 窗口标志每帧相同; 模块级一次拼好, 避免逐帧 IntFlag OR 运算。
_TOOL_BAR_WIN_FLAGS = (
    imgui.WindowFlags.NO_RESIZE
    | imgui.WindowFlags.NO_COLLAPSE
    | imgui.WindowFlags.NO_TITLE_BAR
    | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE
    | imgui.WindowFlags.NO_SCROLLBAR
    | imgui.WindowFlags.NO_SAVED_SETTINGS
    | imgui.WindowFlags.NO_BACKGROUND
)
_HEADER_LABEL_WIDTHS: dict[tuple[tuple[str, ...], float, imgui.Font], tuple[float, ...]] = {}


def _tool_bar_fraction(offset: float, span: float) -> float:
    """``offset`` as a fraction (0..1) of ``span``: how a dropped bar's place is kept across window sizes."""
    if span <= 0.0:
        return 0.0
    return min(1.0, max(0.0, offset / span))


@dataclass(frozen=True)
class HeaderControl:
    """One top-row control: a glyph or icon, its label and the action key it reports."""
    ident: str
    glyph: str
    icon: str
    label: str
    key: str
    selected: bool
    tooltip: str
    description: str


@dataclass(frozen=True)
class ToolBarTheme:
    content_bg: tuple[float, float, float, float]
    border_outer: tuple[float, float, float, float]
    border_inner: tuple[float, float, float, float]
    border_thickness: float = 5.0
    btn_size: float = 64.0
    icon_tint: tuple[float, float, float, float] = (1, 1, 1, 1)
    icon_tint_active: tuple[float, float, float, float] = (1, 1, 1, 1)
    icon_tint_disabled: tuple[float, float, float, float] = (1, 1, 1, 0.14)
    icon_scale: float = 0.56
    icon_circle_ratio: float = 0.38
    icon_circle_alpha: float = 0.1
    collapse_fill: tuple[float, float, float, float] = (1, 0, 0, 1)
    collapse_stroke: tuple[float, float, float, float] = (1, 0, 0, 1)
    collapse_stroke_width: float = 3.0
    collapse_circle_ratio: float = 0.44
    collapse_icon_scale: float = 0.50
    divider_alpha: float = 0.12
    mode_fill: tuple[float, float, float, float] = (42 / 255, 130 / 255, 228 / 255, 1)
    text: tuple[float, float, float, float] = (1, 1, 1, 1)
    text_muted: tuple[float, float, float, float] = (0.5, 0.5, 0.5, 1)


def resolve_tool_bar_theme(theme: Theme) -> ToolBarTheme:
    global _TOOL_BAR_THEME_SOURCE, _TOOL_BAR_THEME_CACHE
    if theme is _TOOL_BAR_THEME_SOURCE and _TOOL_BAR_THEME_CACHE is not None:
        return _TOOL_BAR_THEME_CACHE

    palette = theme.palette
    close = theme.controls.buttons.close
    if is_palette_theme(theme):
        # Idle glyphs use the palette's inactive-icon role (the close fill is
        # a dark neutral plate here); the handle is a neutral plate and an
        # active mode uses the theme's selection color, so red stays a state.
        icon_tint = palette.icon_inactive
        collapse_fill, collapse_stroke = theme.controls.buttons.default.fill.normal, palette.border
        mode_fill = theme.controls.buttons.selected.fill.normal
    else:
        # Neon's authored light glyphs, red handle and pulse-blue mode.
        icon_tint = close.fill.normal
        collapse_fill, collapse_stroke = close.fill.pressed, palette.danger
        mode_fill = (42 / 255, 130 / 255, 228 / 255, 1.0)
    resolved = ToolBarTheme(
        content_bg=palette.overlay_bar_bg,
        border_outer=palette.bg_base,
        border_inner=palette.surface,
        border_thickness=5.0,
        btn_size=64.0,
        icon_tint=icon_tint,
        icon_tint_active=(1.0, 1.0, 1.0, 1.0),
        icon_tint_disabled=(1.0, 1.0, 1.0, 0.14),
        icon_scale=0.56,
        icon_circle_ratio=0.38,
        icon_circle_alpha=0.1,
        collapse_fill=collapse_fill,
        collapse_stroke=collapse_stroke,
        collapse_stroke_width=3.0,
        collapse_circle_ratio=0.44,
        collapse_icon_scale=0.50,
        divider_alpha=0.12,
        mode_fill=mode_fill,
        text=palette.text,
        text_muted=palette.text_muted,
    )
    _TOOL_BAR_THEME_SOURCE = theme
    _TOOL_BAR_THEME_CACHE = resolved
    return resolved


def _tool_bar_action_visuals(
    theme: ToolBarTheme,
    *,
    enabled: bool,
    active: bool,
    normal_tint_u32: int,
    active_tint_u32: int,
    disabled_tint_u32: int,
) -> tuple[int, tuple[float, float, float, float] | None]:
    if not enabled:
        return disabled_tint_u32, None
    if active:
        return active_tint_u32, (*theme.mode_fill[:3], 0.9)
    return normal_tint_u32, None


@dataclass(frozen=True)
class ToolBarSpacing:
    win_pad: float = 8.0
    item_gap: float = _TOOL_BAR_ITEM_GAP
    action_width: float = 48.0
    group_gap: float = 4.0
    divider_width: float = 6.0
    drag_handle_width: float = 40.0


@dataclass(frozen=True)
class ToolBarLayoutMetrics:
    bar_w: float
    bar_h: float
    capsule_rounding: float
    btn_size: float


@dataclass(frozen=True)
class ToolBarAction:
    btn_id: str
    icon_name: str
    tooltip: str
    help_text: str
    action_kind: str
    action_value: str | bool


# (actions, enabled, first_in_row)
ToolBarExpandGroup = tuple[tuple[ToolBarAction, ...], bool, bool]

_HORIZONTAL_ACTIONS = (
    ToolBarAction(
        "##align_toolbar_left", "tools/align/left", "Align Left",
        "Align selected objects to the left edge in the current view", "align", "Align_Left"
    ),
    ToolBarAction(
        "##align_toolbar_hcenter",
        "tools/align/center_horizontal",
        "Align Center Horizontal",
        "Align selected objects to the horizontal center in the current view",
        "center",
        True,
    ),
    ToolBarAction(
        "##align_toolbar_right", "tools/align/right", "Align Right",
        "Align selected objects to the right edge in the current view", "align", "Align_Right"
    ),
)
_VERTICAL_ACTIONS = (
    ToolBarAction(
        "##align_toolbar_up", "tools/align/top", "Align Top",
        "Align selected objects to the top edge in the current view", "align", "Align_Up"
    ),
    ToolBarAction(
        "##align_toolbar_vcenter",
        "tools/align/center_vertical",
        "Align Center Vertical",
        "Align selected objects to the vertical center in the current view",
        "center",
        False,
    ),
    ToolBarAction(
        "##align_toolbar_down", "tools/align/bottom", "Align Bottom",
        "Align selected objects to the bottom edge in the current view", "align", "Align_Down"
    ),
)
_DISTRIBUTE_ACTIONS = (
    ToolBarAction(
        "##align_toolbar_dist_h",
        "tools/align/distribute_horizontal",
        "Distribute Horizontal",
        "Distribute selected objects evenly across the current view",
        "distribute",
        True,
    ),
    ToolBarAction(
        "##align_toolbar_dist_v",
        "tools/align/distribute_vertical",
        "Distribute Vertical",
        "Distribute selected objects evenly down the current view",
        "distribute",
        False,
    ),
)
_PACK_ACTIONS = (
    # The two arrangement planes read as one segment: the active one is filled.
    ToolBarAction(
        "##align_toolbar_plane_ground", "material_symbols/view_in_ar", "Ground arrangement",
        "Lay assets out on the floor; each one stands on Z = 0", "arrangement_plane", "GROUND",
    ),
    ToolBarAction(
        "##align_toolbar_plane_front", "material_symbols/grid_view", "Front arrangement",
        "Stand assets side by side facing the front, like a wall", "arrangement_plane", "VIEW",
    ),
    ToolBarAction(
        "##align_toolbar_pack_h", "tools/align/pack_horizontal", "Arrange complete assets in a row",
        "Arrange complete selected assets from left to right", "pack", "ROW"
    ),
    ToolBarAction(
        "##align_toolbar_pack_v", "tools/align/pack_vertical", "Arrange complete assets in a column",
        "Arrange complete selected assets from top to bottom", "pack", "COLUMN"
    ),
    ToolBarAction(
        "##align_toolbar_pack_grid", "tools/align/pack_grid", "Arrange complete assets in a grid",
        "Arrange complete selected assets in balanced rows and columns", "pack", "GRID"
    ),
    ToolBarAction(
        "##align_toolbar_arrangement_settings", "material_symbols/tune", "Arrangement settings",
        "Open spacing, grouping, anchor and plane settings without moving assets",
        "arrangement_settings", "",
    ),
)
_BOARD_PACK_ACTIONS = tuple(action for action in _PACK_ACTIONS if action.action_kind != "arrangement_plane")
_OVERFLOW_ACTIONS = (
    ToolBarAction("##align_toolbar_more", "material_symbols/more_horiz", "More object tools",
                  "Show object tools that do not fit in the toolbar", "overflow", ""),
)
_FLIP_ACTIONS = (
    ToolBarAction(
        "##align_toolbar_flip_h",
        "tools/align/flip_horizontal",
        "Horizontal Flip",
        "Flip the selected board image horizontally",
        "flip",
        "HORIZONTAL",
    ),
    ToolBarAction(
        "##align_toolbar_flip_v",
        "tools/align/flip_vertical",
        "Vertical Flip",
        "Flip the selected board image vertically",
        "flip",
        "VERTICAL",
    ),
)
_LAYER_ACTIONS = (
    ToolBarAction(
        "##align_toolbar_layer_top", "tools/align/layer_top", "Move to Top Layer",
        "Move the selected board above all other board layers", "layer", "TOP"
    ),
    ToolBarAction(
        "##align_toolbar_layer_up", "material_symbols/expand_less", "Move Layer Up",
        "Move the selected board up by one layer", "layer", "UP"
    ),
    ToolBarAction(
        "##align_toolbar_layer_down",
        "material_symbols/expand_more",
        "Move Layer Down",
        "Move the selected board down by one layer",
        "layer",
        "DOWN",
    ),
    ToolBarAction(
        "##align_toolbar_layer_bottom",
        "tools/align/layer_bottom",
        "Move to Bottom Layer",
        "Move the selected board below all other board layers",
        "layer",
        "BOTTOM",
    ),
)
_MATCH_SIZE_ACTIONS = (
    ToolBarAction(
        "##align_toolbar_match_size",
        "material_symbols/open_in_full",
        "Match size",
        "Scale selected assets to the active asset's length, width or overall size",
        "match_size",
        "",
    ),
)
# (axis, label, icon, help) rows of the match-size menu.
_MATCH_SIZE_OPTIONS = (
    ("LENGTH", "Match length", "material_symbols/width",
     "Scale each asset proportionally to the active asset's length (X)"),
    ("WIDTH", "Match width", "material_symbols/height",
     "Scale each asset proportionally to the active asset's width (Y)"),
    ("OVERALL", "Match overall size", "material_symbols/open_in_full",
     "Scale each asset proportionally so its longest side matches the active asset's"),
)
_STATIC_EXPAND_GROUPS: tuple[ToolBarExpandGroup, ...] = (
    (_HORIZONTAL_ACTIONS, False, True),
    (_VERTICAL_ACTIONS, False, False),
    (_DISTRIBUTE_ACTIONS, False, False),
    (_PACK_ACTIONS, False, False),
    (_FLIP_ACTIONS, False, False),
    (_LAYER_ACTIONS, False, False),
    (_MATCH_SIZE_ACTIONS, False, False),
)


class ToolBarLayout:
    def __init__(
        self,
        theme: ToolBarTheme,
        spacing: ToolBarSpacing = ToolBarSpacing(),
    ) -> None:
        self.theme = theme
        self.spacing = spacing

    def action_width(self, action: ToolBarAction) -> float:
        return self.spacing.action_width

    def expandable_width(self, groups: tuple[ToolBarExpandGroup, ...]) -> float:
        spacing = self.spacing
        width = spacing.item_gap if groups else 0.0
        for actions, _, first_in_row in groups:
            if not first_in_row:
                width += spacing.group_gap + spacing.divider_width + spacing.group_gap
            count = len(actions)
            width += sum(self.action_width(action) for action in actions) + max(0, count - 1) * spacing.item_gap
        return width

    def responsive_groups(
        self, groups: tuple[ToolBarExpandGroup, ...], available_width: float,
    ) -> tuple[tuple[ToolBarExpandGroup, ...], tuple[ToolBarExpandGroup, ...]]:
        """Keep arrangement directly reachable when the full single row cannot fit."""
        if self.expanded_metrics(groups).bar_w <= available_width:
            return groups, ()
        primary = tuple((actions, enabled, True) for actions, enabled, _first in groups
                        if any(action.action_kind == "pack" for action in actions))
        overflow = tuple((actions, enabled, True) for actions, enabled, _first in groups
                         if not any(action.action_kind == "pack" for action in actions))
        return (*primary, (_OVERFLOW_ACTIONS, True, not primary)), overflow

    def collapsed_metrics(self) -> ToolBarLayoutMetrics:
        spacing = self.spacing
        theme = self.theme
        bar_w = (
            spacing.win_pad * 2
            + theme.btn_size
            + spacing.drag_handle_width
            + spacing.item_gap
        )
        bar_h = spacing.win_pad * 2 + theme.btn_size
        capsule_rounding = bar_h * 0.5
        return ToolBarLayoutMetrics(
            bar_w=bar_w,
            bar_h=bar_h,
            capsule_rounding=capsule_rounding,
            btn_size=theme.btn_size,
        )

    def expanded_metrics(self, groups: tuple[ToolBarExpandGroup, ...]) -> ToolBarLayoutMetrics:
        collapsed = self.collapsed_metrics()
        bar_w = collapsed.bar_w + self.expandable_width(groups)
        return ToolBarLayoutMetrics(
            bar_w=bar_w,
            bar_h=collapsed.bar_h,
            capsule_rounding=collapsed.capsule_rounding,
            btn_size=collapsed.btn_size,
        )

    def current_metrics(
        self,
        expand_anim: float,
        groups: tuple[ToolBarExpandGroup, ...],
    ) -> ToolBarLayoutMetrics:
        if expand_anim >= 1.0:
            return self.expanded_metrics(groups)
        if expand_anim <= 0.0:
            return self.collapsed_metrics()
        collapsed = self.collapsed_metrics()
        expand_w = self.expandable_width(groups)
        bar_w = collapsed.bar_w + expand_w * expand_anim
        return ToolBarLayoutMetrics(
            bar_w=bar_w,
            bar_h=collapsed.bar_h,
            capsule_rounding=collapsed.capsule_rounding,
            btn_size=collapsed.btn_size,
        )


class ToolBar:

    _spacing = ToolBarSpacing()

    def _ensure_tool_bar_state(self) -> None:
        if not hasattr(self, "_tool_bar_collapsed"):
            pref = get_pref()
            # Collapse and a dropped bar's place come back from the preferences (``_remember_tool_bar_state``).
            self._tool_bar_collapsed = bool(pref.scene_toolbar_collapsed)
            self._tool_bar_expand_anim = 0.0 if self._tool_bar_collapsed else 1.0
            self._tool_bar_expand_tween = None
            self._tool_bar_dragging = False
            self._tool_bar_arm_drag = False
            self._tool_bar_gesture_dragged = False
            self._tool_bar_drag_metrics = None
            self._tool_bar_hovered_last = False
            self._tool_bar_press_pos: tuple[float, float] | None = None
            self._tool_bar_ui_offset: tuple[float, float] = (0.0, 0.0)
            # Where a drag dropped the bar; it stays there instead of following the selection.
            self._tool_bar_pin: tuple[float, float] | None = None
            # Where it was dropped in an earlier session, as fractions of the view's safe area; it becomes the pin
            # the first time the bar is placed (the view's size is known by then).
            place = (float(pref.scene_toolbar_place[0]), float(pref.scene_toolbar_place[1]))
            self._tool_bar_saved_place: tuple[float, float] | None = place if min(place) >= 0.0 else None
        if not hasattr(self, "_tool_bar_selection_key"):
            self._tool_bar_selection_key = None
            self._tool_bar_selection_bounds = None
            self._tool_bar_drag_bounds = None
            self._tool_bar_arm_middle = False
        if not hasattr(self, "_tool_bar_placement_rect"):
            self._tool_bar_placement_rect = None
            self._tool_bar_placement_selection = None
            self._tool_bar_placement_anchor = None
            self._tool_bar_last_gap_px = None
        if not hasattr(self, "_tool_bar_theme_source"):
            self._tool_bar_theme_source = None
            self._tool_bar_layout_scale = 0.0
            self._tool_bar_frame_safe_rect = None
            self._tool_bar_expandable_width = 0.0
            self._tool_bar_collapsed_metrics = None
            self._tool_bar_expanded_metrics = None
            self._tool_bar_canvas_predicate = None
            self._tool_bar_hover_sound_item_id = -1
            self._tool_bar_hover_sound_seen = -1
            self._tool_bar_draw_list = None
            self._tool_bar_texture_touch_counter = 0
            self._tool_bar_touch_textures = False
            self._tool_bar_icon_geometry_cache = {}
            self._tool_bar_action_rects: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
            self._tool_bar_overflow_groups: tuple[ToolBarExpandGroup, ...] = ()
            self._tool_bar_overflow_selection = None
            self._tool_bar_overflow_close_requested = False
            self._tool_bar_overflow_rect: tuple[float, float, float, float] | None = None
            self._tool_bar_match_size_open_requested = False
            self._tool_bar_match_size_close_requested = False
            self._tool_bar_match_size_selection = None
            self._tool_bar_match_size_rect: tuple[float, float, float, float] | None = None

    def _sync_tool_bar_layout(self, ui_theme: Theme) -> None:
        scale = max(float(self.screen_scale), 1e-6)
        if ui_theme is self._tool_bar_theme_source and scale == self._tool_bar_layout_scale:
            return
        self._tool_bar_theme_source = ui_theme
        self._tool_bar_layout_scale = scale
        self._theme = resolve_tool_bar_theme(ui_theme)
        self._layout = ToolBarLayout(theme=self._theme, spacing=self._spacing)
        self._tool_bar_expandable_width = self._layout.expandable_width(_STATIC_EXPAND_GROUPS)
        self._tool_bar_collapsed_metrics = self._layout.collapsed_metrics()
        self._tool_bar_expanded_metrics = self._layout.expanded_metrics(_STATIC_EXPAND_GROUPS)
        self._tool_bar_btn_size = (self._theme.btn_size, self._theme.btn_size)
        self._tool_bar_icon_tint_u32 = imgui.get_color_u32(self._theme.icon_tint)
        self._tool_bar_active_icon_tint_u32 = imgui.get_color_u32(
            self._theme.icon_tint_active
        )
        self._tool_bar_muted_tint_u32 = imgui.get_color_u32(
            self._theme.icon_tint_disabled
        )
        self._tool_bar_text_tint_u32 = imgui.get_color_u32(self._theme.text)
        self._tool_bar_divider_u32 = imgui.get_color_u32(
            (*self._theme.text[:3], self._theme.divider_alpha)
        )
        self._tool_bar_icon_geometry_cache.clear()

    def _current_tool_bar_metrics(self) -> ToolBarLayoutMetrics:
        collapsed = self._tool_bar_collapsed_metrics
        expanded = self._tool_bar_expanded_metrics
        expand_anim = self._tool_bar_expand_anim
        if expand_anim >= 1.0:
            return expanded
        if expand_anim <= 0.0:
            return collapsed
        return ToolBarLayoutMetrics(
            bar_w=collapsed.bar_w + self._tool_bar_expandable_width * expand_anim,
            bar_h=collapsed.bar_h,
            capsule_rounding=collapsed.capsule_rounding,
            btn_size=collapsed.btn_size,
        )

    def _tool_bar_safe_rect(self):
        cached = self._tool_bar_frame_safe_rect
        if cached is not None:
            return cached
        return get_viewport_safe_rect(
            self.screen_width,
            self.screen_height,
            self.screen_scale,
            area_origin=True,
        )

    def _tool_bar_default_pos(
        self,
        metrics: ToolBarLayoutMetrics,
        *,
        anchor_bar_w: float | None = None,
    ) -> tuple[float, float]:
        """Follow the selected object or the combined bounds of all selected objects, unless pinned."""
        from ..gui.selection_toolbar import selection_toolbar_position

        if self._tool_bar_pin is None and self._tool_bar_saved_place is not None:
            safe = self._tool_bar_safe_rect()
            fx, fy = self._tool_bar_saved_place
            self._tool_bar_saved_place = None
            # _tool_bar_window_pos clamps it, so a smaller window still shows the whole bar.
            self._tool_bar_pin = (safe.x_min + fx * safe.width, safe.y_min + fy * safe.height)
        if self._tool_bar_pin is not None:
            return self._tool_bar_pin
        safe = self._tool_bar_safe_rect()
        bounds = self._tool_bar_drag_bounds if self._tool_bar_dragging else self._tool_bar_selection_bounds
        if bounds is None:
            return safe.x_min, safe.y_min
        return selection_toolbar_position(bounds, (metrics.bar_w, metrics.bar_h), safe,
                                          gap=self._tool_bar_gap_px() / max(float(self.screen_scale), 1e-6),
                                          avoid=self._tool_bar_handle_rects())

    def _tool_bar_handle_rects(self) -> tuple[tuple[float, float, float, float], ...]:
        """The transform tool's handles in this view, as rectangles the bar keeps clear of."""
        context = self.context
        area = context.area if context is not None else None
        region = context.region if context is not None else None
        if area is None or region is None:
            return ()
        scale = float(self.screen_scale)
        return tuple(handle_screen.to_studio(box, region.height, scale)
                     for box in handle_screen.boxes(area.as_pointer()))

    def _tool_bar_gap_px(self) -> float:
        value = getattr(get_pref(), "scene_toolbar_gap_px", _TOOL_BAR_SELECTION_GAP)
        try:
            value = float(value)
        except (TypeError, ValueError):
            value = _TOOL_BAR_SELECTION_GAP
        if not isfinite(value):
            value = _TOOL_BAR_SELECTION_GAP
        value = max(_TOOL_BAR_GAP_MIN, min(value, _TOOL_BAR_GAP_MAX))
        previous = getattr(self, "_tool_bar_last_gap_px", None)
        if previous is not None and value != previous:
            self._tool_bar_ui_offset = (0.0, 0.0)
        self._tool_bar_last_gap_px = value
        return value

    def _set_tool_bar_gap_px(self, value: float) -> None:
        get_pref().scene_toolbar_gap_px = max(_TOOL_BAR_GAP_MIN, min(float(value), _TOOL_BAR_GAP_MAX))
        self._tool_bar_ui_offset = (0.0, 0.0)
        # Spacing is measured from the selection, so choosing one snaps a pinned bar back to it.
        self._tool_bar_pin = None
        self._remember_tool_bar_state()

    def _pin_tool_bar_at_drop(self) -> None:
        """A finished drag keeps the bar where it was dropped instead of re-attaching to the selection."""
        if not self._tool_bar_dragging or self._tool_bar_drag_metrics is None:
            return
        self._tool_bar_pin = self._tool_bar_window_pos(self._tool_bar_drag_metrics)
        self._tool_bar_ui_offset = (0.0, 0.0)
        self._remember_tool_bar_state()

    def _unpin_tool_bar(self) -> None:
        self._tool_bar_pin = None
        self._tool_bar_ui_offset = (0.0, 0.0)
        self._remember_tool_bar_state()

    def _remember_tool_bar_state(self) -> None:
        """Keep the collapse and a dropped bar's place in the preferences, so a restart finds the bar as it was
        left. The place is kept as fractions of the view's safe area (the next session's window may differ); the
        preferences are written on the TIMER, since draw code cannot write RNA."""
        self._tool_bar_saved_place = None
        collapsed = self._tool_bar_collapsed
        place = (-1.0, -1.0)
        if self._tool_bar_pin is not None:
            safe = self._tool_bar_safe_rect()
            place = (_tool_bar_fraction(self._tool_bar_pin[0] - safe.x_min, safe.width),
                     _tool_bar_fraction(self._tool_bar_pin[1] - safe.y_min, safe.height))

        def write(_context: bpy.types.Context | None) -> None:
            pref = get_pref()
            pref.scene_toolbar_collapsed = collapsed
            pref.scene_toolbar_place = place
            mark_preferences_changed()

        self.schedule_action(write)

    def reset_tool_bar_layout(self) -> None:
        """Back to an expanded bar that follows the selection (Preferences › Clear Window Data); the preferences
        are reset by the caller."""
        self._ensure_tool_bar_state()
        if self._tool_bar_expand_tween is not None:
            self._tool_bar_expand_tween.stop()
            self._tool_bar_expand_tween = None
        self._tool_bar_collapsed = False
        self._tool_bar_expand_anim = 1.0
        self._tool_bar_pin = None
        self._tool_bar_saved_place = None
        self._tool_bar_ui_offset = (0.0, 0.0)

    def _hide_tool_bar(self, *, preserve_placement: bool = False) -> None:
        """Withdraw geometry and release gestures even when mouse-up was missed."""
        self._ensure_tool_bar_state()
        self._tool_bar_window_rect = None
        self._tool_bar_action_rects.clear()
        self._tool_bar_overflow_rect = None
        self._tool_bar_match_size_rect = None
        self._tool_bar_match_size_open_requested = False
        self._tool_bar_hovered_last = False
        self._tool_bar_arm_drag = False
        self._tool_bar_arm_middle = False
        self._tool_bar_dragging = False
        self._tool_bar_gesture_dragged = False
        self._tool_bar_press_pos = None
        self._tool_bar_drag_metrics = None
        self._tool_bar_drag_bounds = None
        self._tool_bar_selection_bounds = None
        if not preserve_placement:
            self._tool_bar_selection_key = None
            self._tool_bar_ui_offset = (0.0, 0.0)
        self._tool_bar_placement_rect = None
        self._tool_bar_placement_selection = None
        self._tool_bar_placement_anchor = None
        sound = getattr(CustomWidgets, "sm", None)
        if sound is not None and self._tool_bar_hover_sound_item_id != -1:
            sound.clear_hover(self._tool_bar_hover_sound_item_id)
        self._tool_bar_hover_sound_item_id = self._tool_bar_hover_sound_seen = -1

    def _update_tool_bar_target(self) -> bool:
        from ..gui.selection_toolbar import selection_toolbar_target

        target = selection_toolbar_target(self)
        if target is None:
            self._hide_tool_bar()
            return False
        key, bounds = target
        if key != self._tool_bar_selection_key:
            self._hide_tool_bar()
        self._tool_bar_selection_key = key
        self._tool_bar_selection_bounds = bounds
        return True

    def _tool_bar_window_pos(
        self,
        metrics: ToolBarLayoutMetrics,
        *,
        anchor_bar_w: float | None = None,
    ) -> tuple[float, float]:
        self._ensure_tool_bar_state()
        default_x, default_y = self._tool_bar_default_pos(metrics, anchor_bar_w=anchor_bar_w)
        ui_offset = self._tool_bar_ui_offset
        bar_x = default_x + ui_offset[0] / self.screen_scale
        bar_y = default_y + ui_offset[1] / self.screen_scale
        safe = self._tool_bar_safe_rect()
        return clamp_pos((bar_x, bar_y), (metrics.bar_w, metrics.bar_h), safe)

    def _toggle_tool_bar_collapsed(self) -> None:
        self._ensure_tool_bar_state()
        self._tool_bar_collapsed = not self._tool_bar_collapsed
        self._remember_tool_bar_state()
        target = 0.0 if self._tool_bar_collapsed else 1.0
        if self._tool_bar_expand_tween is not None:
            self._tool_bar_expand_tween.stop()
        self._tool_bar_expand_tween = self.animation_system.add(
            Tween(
                self._tool_bar_expand_anim,
                target,
                duration=_TOOL_BAR_COLLAPSE_ANIM_DURATION,
                easing=Easing.ease_out_quad,
                on_update=lambda value: setattr(self, "_tool_bar_expand_anim", value),
            )
        )

    def _tool_bar_pos_metrics(self, metrics: ToolBarLayoutMetrics) -> ToolBarLayoutMetrics:
        self._ensure_tool_bar_state()
        if self._tool_bar_dragging and self._tool_bar_drag_metrics is not None:
            return self._tool_bar_drag_metrics
        return metrics

    def _tool_bar_pointer_moved(self) -> bool:
        if self._tool_bar_press_pos is None:
            return False
        mx, my = imgui.get_mouse_pos()
        px, py = self._tool_bar_press_pos
        return abs(mx - px) + abs(my - py) >= _TOOL_BAR_DRAG_THRESHOLD

    def _tool_bar_update_gesture_dragged(self) -> None:
        if not self._tool_bar_arm_drag or not imgui.is_mouse_down(imgui.MouseButton.LEFT):
            return
        if self._tool_bar_pointer_moved():
            self._tool_bar_gesture_dragged = True

    def _tool_bar_apply_drag_offset(
        self,
        metrics: ToolBarLayoutMetrics,
        *,
        anchor_bar_w: float,
    ) -> None:
        """在 begin 之前更新偏移，避免同帧 set_window_pos 导致 chrome 与图标分离。"""
        self._ensure_tool_bar_state()
        if self._tool_bar_placement_rect is not None:
            return
        can_interact = self._tool_bar_hovered_last or self._tool_bar_dragging

        if imgui.is_mouse_clicked(imgui.MouseButton.LEFT) and can_interact:
            self._tool_bar_arm_drag = True
            self._tool_bar_press_pos = imgui.get_mouse_pos()
        if imgui.is_mouse_clicked(imgui.MouseButton.MIDDLE) and can_interact:
            self._tool_bar_arm_middle = True

        self._tool_bar_update_gesture_dragged()

        drag_btn = None
        use_mouse_delta = False
        if imgui.is_mouse_dragging(imgui.MouseButton.MIDDLE) and self._tool_bar_arm_middle:
            drag_btn = imgui.MouseButton.MIDDLE
        elif self._tool_bar_gesture_dragged and imgui.is_mouse_down(imgui.MouseButton.LEFT):
            drag_btn = imgui.MouseButton.LEFT
            use_mouse_delta = True
        elif imgui.is_mouse_dragging(imgui.MouseButton.LEFT) and (
            self._tool_bar_arm_drag or self._tool_bar_dragging
        ):
            drag_btn = imgui.MouseButton.LEFT

        if drag_btn is None:
            return

        if use_mouse_delta:
            io = imgui.get_io()
            delta = (io.mouse_delta[0], io.mouse_delta[1])
        else:
            delta = imgui.get_mouse_drag_delta(drag_btn)

        if delta[0] == 0.0 and delta[1] == 0.0:
            return

        if (
            drag_btn != imgui.MouseButton.MIDDLE
            and not self._tool_bar_dragging
            and not use_mouse_delta
        ):
            moved = abs(delta[0]) + abs(delta[1])
            if moved < _TOOL_BAR_DRAG_THRESHOLD:
                return

        self._tool_bar_dragging = True
        self._tool_bar_gesture_dragged = True
        if self._tool_bar_drag_metrics is None:
            self._tool_bar_drag_metrics = metrics
            self._tool_bar_drag_bounds = self._tool_bar_selection_bounds

        drag_metrics = self._tool_bar_drag_metrics
        ui_offset = list(self._tool_bar_ui_offset)
        ui_offset[0] += delta[0] * self.screen_scale
        ui_offset[1] += delta[1] * self.screen_scale
        self._tool_bar_ui_offset = (ui_offset[0], ui_offset[1])
        if not use_mouse_delta:
            imgui.reset_mouse_drag_delta(drag_btn)

        default_x, default_y = self._tool_bar_default_pos(drag_metrics, anchor_bar_w=anchor_bar_w)
        bar_x, bar_y = self._tool_bar_window_pos(drag_metrics, anchor_bar_w=anchor_bar_w)
        self._tool_bar_ui_offset = (
            (bar_x - default_x) * self.screen_scale,
            (bar_y - default_y) * self.screen_scale,
        )

    def _snap_to_pixel(self, value: float) -> float:
        scale = max(self.screen_scale, 1.0)
        return round(value * scale) / scale

    def _snap_rect(
        self,
        pmin: tuple[float, float],
        pmax: tuple[float, float],
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        return (
            (self._snap_to_pixel(pmin[0]), self._snap_to_pixel(pmin[1])),
            (self._snap_to_pixel(pmax[0]), self._snap_to_pixel(pmax[1])),
        )

    def _draw_tool_bar_chrome(self, metrics: ToolBarLayoutMetrics) -> None:
        theme = self._theme
        border = theme.border_thickness
        win_pos = imgui.get_window_pos()
        win_size = imgui.get_window_size()
        pmin, pmax = self._snap_rect(
            win_pos,
            (win_pos[0] + win_size[0], win_pos[1] + win_size[1]),
        )
        rounding = metrics.capsule_rounding
        dl = self._tool_bar_draw_list
        border_u32 = imgui.get_color_u32(theme.border_outer)
        inner_u32 = imgui.get_color_u32(theme.border_inner)
        content_u32 = imgui.get_color_u32(theme.content_bg)

        # 三层实心填充环：每层恰好 border 宽，避免 add_rect 描边居中导致的分层/减半
        draw_smooth_rect_filled(dl, pmin, pmax, border_u32, rounding, target="surfaces")
        draw_smooth_rect_filled(
            dl,
            (pmin[0] + border, pmin[1] + border),
            (pmax[0] - border, pmax[1] - border),
            inner_u32,
            max(0.0, rounding - border),
            target="surfaces",
        )
        content_inset = border * 2.0
        draw_smooth_rect_filled(
            dl,
            (pmin[0] + content_inset, pmin[1] + content_inset),
            (pmax[0] - content_inset, pmax[1] - content_inset),
            content_u32,
            max(0.0, rounding - content_inset),
            target="surfaces",
        )

    def _tool_bar_end_gesture(self) -> None:
        if imgui.is_mouse_released(imgui.MouseButton.LEFT):
            self._pin_tool_bar_at_drop()
            self._tool_bar_arm_drag = False
            self._tool_bar_dragging = False
            self._tool_bar_gesture_dragged = False
            self._tool_bar_drag_metrics = None
            self._tool_bar_drag_bounds = None
            self._tool_bar_press_pos = None
        if imgui.is_mouse_released(imgui.MouseButton.MIDDLE):
            self._pin_tool_bar_at_drop()
            self._tool_bar_arm_middle = False
            self._tool_bar_dragging = False
            self._tool_bar_drag_metrics = None
            self._tool_bar_drag_bounds = None
            if not imgui.is_mouse_down(imgui.MouseButton.LEFT):
                self._tool_bar_gesture_dragged = False
                self._tool_bar_arm_drag = False
                self._tool_bar_press_pos = None

    def _draw_tool_bar_icon(
        self,
        screen_pos: tuple[float, float],
        icon_name: str,
        size: tuple[float, float],
        *,
        icon_scale: float,
        icon_tint_u32: int,
        collapse: bool = False,
        show_hover_circle: bool = False,
        base_circle_color: tuple[float, float, float, float] | None = None,
    ) -> None:
        theme = self._theme
        btn_w, btn_h = size
        cx = screen_pos[0] + btn_w * 0.5
        cy = screen_pos[1] + btn_h * 0.5
        dl = self._tool_bar_draw_list

        if base_circle_color is not None:
            draw_circle_filled(
                dl, (cx, cy), btn_h * theme.icon_circle_ratio, base_circle_color
            )

        if collapse:
            side = min(btn_w, btn_h)
            radius = side * theme.collapse_circle_ratio
            stroke = theme.collapse_stroke_width
            draw_circle_filled(dl, (cx, cy), radius, theme.collapse_stroke)
            draw_circle_filled(
                dl, (cx, cy), max(0.0, radius - stroke), theme.collapse_fill
            )
        elif show_hover_circle:
            # Action cells are intentionally narrow; hover feedback keeps the
            # original height-based diameter instead of shrinking with them.
            radius = btn_h * theme.icon_circle_ratio
            text = theme.text
            draw_circle_filled(
                dl, (cx, cy), radius, (*text[:3], theme.icon_circle_alpha)
            )

        tex = TexturePool.TEXTURE_MAP.get(icon_name)
        if tex is None:
            icon = TexturePool.get_tex_id(icon_name)
            tex = TexturePool.get_tex(icon)
        else:
            if self._tool_bar_touch_textures and icon_name in TexturePool._texture_lru:
                TexturePool._texture_lru.move_to_end(icon_name)
            icon = id(tex)
        cached_geometry = self._tool_bar_icon_geometry_cache.get(icon_name)
        geometry_key = (icon, btn_w, btn_h, icon_scale)
        if cached_geometry is None or cached_geometry[0] != geometry_key:
            icon_h = btn_h * icon_scale
            scale = icon_h / max(tex.height, 1)
            icon_draw_w = tex.width * scale
            icon_draw_h = tex.height * scale
            cached_geometry = (
                geometry_key,
                (btn_w - icon_draw_w) * 0.5,
                (btn_h - icon_draw_h) * 0.5,
                icon_draw_w,
                icon_draw_h,
            )
            self._tool_bar_icon_geometry_cache[icon_name] = cached_geometry
        _, offset_x, offset_y, icon_draw_w, icon_draw_h = cached_geometry
        ix = screen_pos[0] + offset_x
        iy = screen_pos[1] + offset_y
        dl.add_image(
            icon,
            (ix, iy),
            (ix + icon_draw_w, iy + icon_draw_h),
            col=icon_tint_u32,
        )

    def _finish_tool_bar_hover_sound(self) -> None:
        previous = self._tool_bar_hover_sound_item_id
        current = self._tool_bar_hover_sound_seen
        if previous != -1 and previous != current:
            CustomWidgets.sm.clear_hover(previous)
        self._tool_bar_hover_sound_item_id = current

    def _invoke_tool_bar_action(self, action: ToolBarAction) -> None:
        kind = action.action_kind
        value = action.action_value
        context = self.context
        if kind == "align":
            bpy.ops.bas.object_align_by_view(
                "INVOKE_DEFAULT", True, align_mode=str(value)
            )
        elif kind == "center":
            from ...align_object.center_align_by_view import (
                get_center_align_by_view_ops_kwargs,
            )

            kwargs = get_center_align_by_view_ops_kwargs(context, bool(value))
            bpy.ops.bas.align_object("EXEC_DEFAULT", True, **kwargs)
        elif kind == "distribute":
            from ...align_object.distribute_by_view import (
                get_distribute_by_view_ops_kwargs,
            )

            kwargs = get_distribute_by_view_ops_kwargs(context, bool(value))
            if kwargs:
                bpy.ops.bas.align_object("EXEC_DEFAULT", True, **kwargs)
        elif kind == "pack":
            self.asset_arrangement.arrange(mode=str(value))
        elif kind == "arrangement_plane":
            self.asset_arrangement.arrange(plane=str(value), mode="AUTO")
        elif kind == "overflow":
            if imgui.is_popup_open(_TOOL_BAR_OVERFLOW_POPUP):
                self._tool_bar_overflow_close_requested = True
            else:
                self._tool_bar_overflow_close_requested = False
                self._tool_bar_overflow_selection = self._tool_bar_selection_key
                imgui.open_popup(_TOOL_BAR_OVERFLOW_POPUP)
        elif kind == "arrangement_settings":
            self.asset_arrangement.toggle()
        elif kind == "match_size":
            # Opened at toolbar-window level so it also works from the overflow popup.
            if imgui.is_popup_open(_TOOL_BAR_MATCH_SIZE_POPUP):
                self._tool_bar_match_size_close_requested = True
            else:
                self._tool_bar_match_size_close_requested = False
                self._tool_bar_match_size_open_requested = True
        elif kind == "flip":
            bpy.ops.bas.draw_image_flip("INVOKE_DEFAULT", True, direction=str(value))
        elif kind == "layer":
            bpy.ops.bas.draw_image_layer_y_move(
                "INVOKE_DEFAULT", True, direction=str(value)
            )

    def _tool_bar_arrangement_plane(self) -> str:
        return self.asset_arrangement.plane_for(tuple(self.context.selected_objects))

    @staticmethod
    def _tool_bar_unavailable_reason(action: ToolBarAction) -> str:
        if action.action_kind in {"align", "center"}:
            return "Select at least one object in the 3D View"
        if action.action_kind in {
            "distribute", "pack", "arrangement_plane", "arrangement_settings",
        }:
            return "Select at least two objects in the 3D View"
        if action.action_kind in {"flip", "layer"}:
            return "Select at least one image board"
        if action.action_kind == "match_size":
            return "Select at least two assets and click the one whose size the others should match"
        return "This tool is unavailable in the current context"

    def _draw_tool_bar_action_tooltip(
        self,
        action: ToolBarAction,
        enabled: bool,
        anchor: tuple[tuple[float, float], tuple[float, float]],
        *,
        active_plane: str = "",
        follow_view: bool = False,
    ) -> None:
        title = action.tooltip
        tips = [action.help_text]
        if action.action_kind == "arrangement_plane":
            tips.append("The current arrangement plane" if active_plane == action.action_value
                        else "Click to arrange the selection here")
            if action.action_value == "VIEW":
                tips.append("Follows the view at each click" if follow_view else "Fixed board plane")
        elif action.action_kind == "pack":
            tips.append("Right-click to adjust arrangement settings")
        if not enabled:
            tips.append("Unavailable: " + self._tool_bar_unavailable_reason(action))
        draw_text_tooltip(
            self,
            _T(title),
            tuple(_T(tip) for tip in tips),
            anchor=anchor,
            safe_rect=self._tool_bar_safe_rect(),
            preferred="BELOW",
            hover_key=f"toolbar:{action.btn_id}",
            hover_delay_ms=0.0,
        )

    def _tool_bar_capabilities(
        self,
        context,
    ) -> tuple[bool, bool, bool, bool, bool, bool]:
        canvas_predicate = self._tool_bar_canvas_predicate
        if canvas_predicate is None:
            from ...utils.canvas_type import is_layer_object

            canvas_predicate = is_layer_object
            self._tool_bar_canvas_predicate = canvas_predicate

        selected = context.selected_objects
        selected_count = len(selected)
        area = context.area
        space = context.space_data
        has_view = bool(
            area is not None
            and area.type == "VIEW_3D"
            and space is not None
            and getattr(space, "region_3d", None) is not None
        )
        can_align = selected_count > 0 and has_view
        can_distribute = selected_count >= 2
        can_pack = selected_count >= 2 and has_view
        can_flip = can_layer = False
        for obj in selected:
            try:
                if canvas_predicate(obj):
                    can_layer = True
                    # A board's generation placeholder takes layers but has no picture to flip yet.
                    can_flip = can_flip or not is_board_placeholder(obj)
            except ReferenceError:
                continue
        active = context.active_object
        can_match = selected_count >= 2 and active is not None and active in selected
        return can_align, can_distribute, can_pack, can_flip, can_layer, can_match

    def _draw_tool_bar_collapse_button(self) -> None:
        self._ensure_tool_bar_state()
        theme = self._theme
        btn_size = (theme.btn_size, theme.btn_size)
        clicked = CustomWidgets.invisible_button("##align_toolbar_collapse", btn_size)
        hovered = imgui.is_item_hovered()
        item_min = imgui.get_item_rect_min()
        item_max = imgui.get_item_rect_max()
        self._draw_tool_bar_icon(
            item_min,
            "tools/align/drawer",
            btn_size,
            icon_scale=theme.collapse_icon_scale,
            icon_tint_u32=getattr(self, "_tool_bar_text_tint_u32", 0xFFFFFFFF),
            collapse=True,
        )
        if hovered:
            tooltip = _T("Expand Toolbar") if self._tool_bar_collapsed else _T("Collapse Toolbar")
            explanation = _T(
                "Show all object tools"
                if self._tool_bar_collapsed
                else "Hide object tools and keep the toolbar handle"
            )
            draw_text_tooltip(
                self,
                tooltip,
                (explanation,),
                anchor=(item_min, item_max),
                safe_rect=self._tool_bar_safe_rect(),
                preferred="BELOW",
                hover_key="toolbar:collapse",
                hover_delay_ms=0.0,
            )
        if clicked and not self._tool_bar_gesture_dragged:
            self._toggle_tool_bar_collapsed()

    def _draw_tool_bar_drag_button(self) -> None:
        theme = self._theme
        btn_size = (self._spacing.drag_handle_width, theme.btn_size)
        imgui.invisible_button("##align_toolbar_drag_handle", btn_size)
        item_min = imgui.get_item_rect_min()
        self._draw_tool_bar_icon(
            item_min,
            _TOOL_BAR_DRAG_ICON,
            btn_size,
            icon_scale=theme.icon_scale,
            icon_tint_u32=self._tool_bar_icon_tint_u32,
        )
        if imgui.is_item_hovered():
            if imgui.is_mouse_double_clicked(imgui.MouseButton.LEFT):
                self._unpin_tool_bar()
            draw_text_tooltip(
                self, _T("Move toolbar"),
                (_T("Right-click to adjust spacing"), _T("Double-click to snap back to the selection")),
                anchor=(item_min, imgui.get_item_rect_max()), safe_rect=self._tool_bar_safe_rect(),
                preferred="BELOW", hover_key="toolbar:placement",
            )
            if imgui.is_mouse_clicked(imgui.MouseButton.RIGHT):
                self._tool_bar_placement_selection = self._tool_bar_selection_key
                # The menu opens beside the handle and stays there while the toolbar moves.
                self._tool_bar_placement_anchor = (tuple(item_min), tuple(imgui.get_item_rect_max()))
                imgui.open_popup(_TOOL_BAR_PLACEMENT_POPUP)

    def _draw_tool_bar_placement(self) -> None:
        """The handle's right-click menu: one slider for the distance from the selection."""
        self._tool_bar_placement_rect = None
        if not imgui.is_popup_open(_TOOL_BAR_PLACEMENT_POPUP):
            return
        anchor = self._tool_bar_placement_anchor
        unit = ui_unit(self.screen_scale)
        label = _T("Toolbar spacing")
        width, height = menu_slider_row_size(label, f"{_TOOL_BAR_GAP_MAX:.0f} px", unit=unit)
        pad = 6.0 * unit
        size = (width + pad * 2, height + pad * 2)
        if anchor is not None:
            position, _side = place_hover_overlay(anchor, size, self._tool_bar_safe_rect(), preferred="BELOW",
                                                  align="LEFT", gap=8.0 * unit)
            imgui.set_next_window_pos(position, imgui.Cond.ALWAYS)
        imgui.set_next_window_size(size, imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (pad, pad))
        try:
            if not imgui.begin_popup(_TOOL_BAR_PLACEMENT_POPUP, imgui.WindowFlags.NO_BACKGROUND):
                return
            try:
                if self._tool_bar_placement_selection != self._tool_bar_selection_key:
                    imgui.close_current_popup()
                    return
                x, y = imgui.get_window_pos()
                self._tool_bar_placement_rect = (x, y, size[0], size[1])
                overlay = getattr(self, "overlay_manager", None)
                if overlay is not None:
                    overlay.register_current_window(level=OverlayLevel.POPUP, owner="toolbar:placement")
                draw_framed_surface(imgui.get_window_draw_list(), (x, y), (x + size[0], y + size[1]), unit=unit,
                                    rounding=14.0 * unit)
                gap = draw_menu_slider_row(
                    "##ToolbarGap", label, self._tool_bar_gap_px(), minimum=_TOOL_BAR_GAP_MIN,
                    maximum=_TOOL_BAR_GAP_MAX, default=_TOOL_BAR_SELECTION_GAP, width=width, unit=unit,
                    icon=material_icon("gap_above"),
                    reset_tip=_T("Restore default: {value}").format(value=f"{_TOOL_BAR_SELECTION_GAP:.0f} px"))
                if gap is not None:
                    self._set_tool_bar_gap_px(gap)
                if imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
                    imgui.close_current_popup()
            finally:
                imgui.end_popup()
        finally:
            imgui.pop_style_var()

    def _draw_tool_bar_overflow(self) -> None:
        self._tool_bar_overflow_rect = None
        if not imgui.is_popup_open(_TOOL_BAR_OVERFLOW_POPUP):
            return
        safe = self._tool_bar_safe_rect()
        unit = ui_unit(self.screen_scale)
        width = min(300.0 * unit, safe.width)
        imgui.set_next_window_size((width, 0.0), imgui.Cond.ALWAYS)
        imgui.set_next_window_size_constraints((1.0, 1.0), (safe.width, safe.height))
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (6.0 * unit, 6.0 * unit))
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (10.0 * unit, 10.0 * unit))
        try:
            if not imgui.begin_popup(_TOOL_BAR_OVERFLOW_POPUP, imgui.WindowFlags.NO_BACKGROUND):
                return
            try:
                if (self._tool_bar_overflow_close_requested or not self._tool_bar_overflow_groups
                        or self._tool_bar_overflow_selection != self._tool_bar_selection_key):
                    self._tool_bar_overflow_close_requested = False
                    imgui.close_current_popup()
                    return
                x, y = imgui.get_window_pos()
                w, h = imgui.get_window_size()
                self._tool_bar_overflow_rect = (x, y, w, h)
                draw_framed_surface(imgui.get_window_draw_list(), (x, y), (x + w, y + h), unit=unit)
                self.overlay_manager.register_current_window(level=OverlayLevel.POPUP,
                                                             owner="toolbar:overflow")
                for actions, enabled, _first in self._tool_bar_overflow_groups:
                    for action in actions:
                        clicked = scene_button(action.btn_id, _T(action.tooltip), icon=action.icon_name,
                                               size=(max(1.0, imgui.get_content_region_avail()[0]), 36.0 * unit),
                                               unit=unit, kind="row", label_size=17)
                        item_min = tuple(imgui.get_item_rect_min())
                        item_max = tuple(imgui.get_item_rect_max())
                        self._tool_bar_action_rects[action.btn_id] = (item_min, item_max)
                        if imgui.is_item_hovered():
                            self._draw_tool_bar_action_tooltip(
                                action, enabled, (item_min, item_max)
                            )
                        if clicked and enabled:
                            imgui.close_current_popup()
                            with self.context.temp_override():
                                self._invoke_tool_bar_action(action)
                            return
            finally:
                imgui.end_popup()
        finally:
            imgui.pop_style_var(2)

    def _draw_tool_bar_match_size(self) -> None:
        self._tool_bar_match_size_rect = None
        if self._tool_bar_match_size_open_requested:
            self._tool_bar_match_size_open_requested = False
            self._tool_bar_match_size_selection = self._tool_bar_selection_key
            imgui.open_popup(_TOOL_BAR_MATCH_SIZE_POPUP)
        if not imgui.is_popup_open(_TOOL_BAR_MATCH_SIZE_POPUP):
            return
        safe = self._tool_bar_safe_rect()
        unit = ui_unit(self.screen_scale)
        width = min(280.0 * unit, safe.width)
        imgui.set_next_window_size((width, 0.0), imgui.Cond.ALWAYS)
        imgui.set_next_window_size_constraints((1.0, 1.0), (safe.width, safe.height))
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (6.0 * unit, 6.0 * unit))
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (10.0 * unit, 10.0 * unit))
        try:
            if not imgui.begin_popup(_TOOL_BAR_MATCH_SIZE_POPUP, imgui.WindowFlags.NO_BACKGROUND):
                return
            try:
                if (self._tool_bar_match_size_close_requested
                        or self._tool_bar_match_size_selection != self._tool_bar_selection_key):
                    self._tool_bar_match_size_close_requested = False
                    imgui.close_current_popup()
                    return
                x, y = imgui.get_window_pos()
                w, h = imgui.get_window_size()
                self._tool_bar_match_size_rect = (x, y, w, h)
                draw_framed_surface(imgui.get_window_draw_list(), (x, y), (x + w, y + h), unit=unit)
                self.overlay_manager.register_current_window(level=OverlayLevel.POPUP,
                                                             owner="toolbar:match_size")
                for axis, label, icon, tip in _MATCH_SIZE_OPTIONS:
                    clicked = scene_button(f"##align_toolbar_match_size_{axis}", _T(label), icon=icon,
                                           size=(max(1.0, imgui.get_content_region_avail()[0]), 36.0 * unit),
                                           unit=unit, kind="row", label_size=17)
                    if imgui.is_item_hovered():
                        draw_text_tooltip(
                            self, _T(label), (_T(tip),),
                            anchor=(tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())),
                            safe_rect=safe, preferred="RIGHT",
                            hover_key=f"toolbar:match_size:{axis}", hover_delay_ms=0.0,
                        )
                    if clicked:
                        imgui.close_current_popup()
                        with self.context.temp_override():
                            bpy.ops.bas.match_asset_size("INVOKE_DEFAULT", True, axis=axis)
                        return
            finally:
                imgui.end_popup()
        finally:
            imgui.pop_style_var(2)

    def _draw_tool_bar_action_group(
        self,
        actions: tuple[ToolBarAction, ...],
        enabled: bool,
        *,
        first_in_row: bool,
    ) -> None:
        theme = self._theme
        spacing = self._spacing
        btn_size = self._tool_bar_btn_size
        icon_scale = theme.icon_scale
        invisible_button = imgui.invisible_button
        is_item_hovered = imgui.is_item_hovered
        get_item_rect_min = imgui.get_item_rect_min
        same_line = imgui.same_line
        if not first_in_row:
            same_line(0, spacing.group_gap)
            cp = imgui.get_cursor_screen_pos()
            imgui.dummy((spacing.divider_width, theme.btn_size))
            center_x = cp[0] + spacing.divider_width * 0.5
            self._tool_bar_draw_list.add_line(
                (center_x, cp[1] + theme.btn_size * 0.15),
                (center_x, cp[1] + theme.btn_size * 0.85),
                self._tool_bar_divider_u32,
                1.0,
            )
            same_line(0, spacing.group_gap)

        for index, action in enumerate(actions):
            btn_size = (self._layout.action_width(action), theme.btn_size)
            if index != 0:
                same_line(0, spacing.item_gap)
            is_plane = action.action_kind == "arrangement_plane"
            follow_view = False
            active_plane = ""
            if is_plane:
                active_plane = self._tool_bar_arrangement_plane()
                follow_view = self.asset_arrangement.arrangement_state()[1]
            clicked = invisible_button(action.btn_id, btn_size)
            hovered = is_item_hovered()
            if hovered:
                item_id = imgui.get_item_id()
                self._tool_bar_hover_sound_seen = item_id
                CustomWidgets._play_widget_sound(
                    "button", "hover", sound_key=action.icon_name, item_id=item_id
                )
            if clicked:
                CustomWidgets._play_widget_sound(
                    "button", "click", sound_key=action.icon_name
                )
            item_min = get_item_rect_min()
            self._tool_bar_action_rects[action.btn_id] = (tuple(item_min), tuple(imgui.get_item_rect_max()))
            icon_name = action.icon_name
            icon_tint_u32, base_circle_color = _tool_bar_action_visuals(
                theme,
                enabled=enabled,
                active=is_plane and active_plane == action.action_value,
                normal_tint_u32=self._tool_bar_icon_tint_u32,
                active_tint_u32=self._tool_bar_active_icon_tint_u32,
                disabled_tint_u32=self._tool_bar_muted_tint_u32,
            )
            self._draw_tool_bar_icon(
                item_min,
                icon_name,
                btn_size,
                icon_scale=icon_scale,
                icon_tint_u32=icon_tint_u32,
                show_hover_circle=hovered and enabled,
                base_circle_color=base_circle_color,
            )
            if hovered:
                self._draw_tool_bar_action_tooltip(
                    action,
                    enabled,
                    (tuple(item_min), tuple(imgui.get_item_rect_max())),
                    active_plane=active_plane,
                    follow_view=follow_view,
                )
            if clicked and enabled and not self._tool_bar_gesture_dragged:
                with self.context.temp_override():
                    self._invoke_tool_bar_action(action)
            elif (hovered and enabled and action.action_kind == "pack"
                  and not self._tool_bar_gesture_dragged
                  and imgui.is_mouse_clicked(imgui.MouseButton.RIGHT)):
                self.asset_arrangement.open(str(action.action_value))

    def _draw_tool_bar_expandable_content(
        self,
        groups: tuple[ToolBarExpandGroup, ...],
    ) -> None:
        self._ensure_tool_bar_state()
        expand_anim = self._tool_bar_expand_anim
        if expand_anim <= 0.0:
            return

        layout = self._layout
        rest_w = self._tool_bar_expandable_width * expand_anim
        if rest_w <= 0.5:
            return

        imgui.same_line(0, self._spacing.item_gap * expand_anim)
        clip_min = imgui.get_cursor_screen_pos()
        clip_max = (clip_min[0] + rest_w, clip_min[1] + layout.theme.btn_size)
        imgui.push_clip_rect(clip_min, clip_max, True)

        for actions, enabled, first_in_row in groups:
            self._draw_tool_bar_action_group(actions, enabled, first_in_row=first_in_row)

        imgui.pop_clip_rect()

    def draw_tool_bar(self) -> None:
        # Layer/alignment tools are opt-in from the right sidebar.
        if not getattr(get_pref(), "show_tool_bar", False):
            self._hide_tool_bar()
            return
        self._ensure_tool_bar_state()
        self._tool_bar_action_rects.clear()
        if not self._update_tool_bar_target():
            return
        ui_theme = get_theme()
        self._sync_tool_bar_layout(ui_theme)
        self._tool_bar_hover_sound_seen = -1
        self._tool_bar_frame_safe_rect = get_viewport_safe_rect(
            self.screen_width,
            self.screen_height,
            self.screen_scale,
            area_origin=True,
        )
        context = self.context
        spacing = self._spacing

        can_align, can_distribute, can_pack, can_flip, can_layer, can_match = (
            self._tool_bar_capabilities(context)
        )

        # Board mode lays out on the front only; the plane segment hides.
        pack_actions = (_BOARD_PACK_ACTIONS if is_board_view(context.region_data) else _PACK_ACTIONS)
        expand_groups: tuple[ToolBarExpandGroup, ...] = (
            (_HORIZONTAL_ACTIONS, can_align, True),
            (_VERTICAL_ACTIONS, can_align, False),
            (_DISTRIBUTE_ACTIONS, can_distribute, False),
            (pack_actions, can_pack, False),
            (_FLIP_ACTIONS, can_flip, False),
            (_LAYER_ACTIONS, can_layer, False),
            (_MATCH_SIZE_ACTIONS, can_match, False),
        )

        expand_groups, self._tool_bar_overflow_groups = self._layout.responsive_groups(
            expand_groups, self._tool_bar_frame_safe_rect.width)
        self._tool_bar_expandable_width = self._layout.expandable_width(expand_groups)
        self._tool_bar_expanded_metrics = self._layout.expanded_metrics(expand_groups)
        expanded_metrics = self._tool_bar_expanded_metrics
        anchor_bar_w = expanded_metrics.bar_w
        metrics = self._current_tool_bar_metrics()
        self._tool_bar_apply_drag_offset(metrics, anchor_bar_w=anchor_bar_w)
        pos_metrics = self._tool_bar_pos_metrics(metrics)
        bar_x, bar_y = self._tool_bar_window_pos(pos_metrics, anchor_bar_w=anchor_bar_w)
        bar_x = self._snap_to_pixel(bar_x)
        bar_y = self._snap_to_pixel(bar_y)
        self._tool_bar_window_rect = (bar_x, bar_y, pos_metrics.bar_w, pos_metrics.bar_h)

        imgui.set_next_window_pos((bar_x, bar_y), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((pos_metrics.bar_w, pos_metrics.bar_h), imgui.Cond.ALWAYS)

        win_flags = _TOOL_BAR_WIN_FLAGS
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (spacing.win_pad, spacing.win_pad))
        imgui.push_style_var(imgui.StyleVar.WINDOW_ROUNDING, 0.0)
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (spacing.item_gap, 0))
        transparent = _TRANSPARENT
        imgui.push_style_color(imgui.Col.WINDOW_BG, transparent)
        imgui.push_style_color(imgui.Col.BUTTON, transparent)
        imgui.push_style_color(imgui.Col.BUTTON_HOVERED, transparent)
        imgui.push_style_color(imgui.Col.BUTTON_ACTIVE, transparent)

        imgui.begin("##AlignToolBar", False, win_flags)
        self._tool_bar_draw_list = imgui.get_window_draw_list()
        self._tool_bar_texture_touch_counter = (
            self._tool_bar_texture_touch_counter + 1
        ) % 60
        self._tool_bar_touch_textures = self._tool_bar_texture_touch_counter == 0

        self._draw_tool_bar_chrome(pos_metrics)

        self._draw_tool_bar_collapse_button()
        self._draw_tool_bar_expandable_content(expand_groups)
        imgui.set_cursor_pos(
            (pos_metrics.bar_w - spacing.win_pad - spacing.drag_handle_width, spacing.win_pad)
        )
        self._draw_tool_bar_drag_button()

        self._finish_tool_bar_hover_sound()
        self._tool_bar_end_gesture()
        self._tool_bar_hovered_last = imgui.is_window_hovered(imgui.HoveredFlags.CHILD_WINDOWS)
        self._draw_tool_bar_placement()
        self._draw_tool_bar_overflow()
        self._draw_tool_bar_match_size()

        imgui.end()
        self._tool_bar_draw_list = None
        imgui.pop_style_color(4)
        imgui.pop_style_var(3)

    def _header_label_widths(self, labels: tuple[str, ...], unit: float) -> tuple[float, ...]:
        """Measured label extents, cached per font, size and translated text."""
        font = imgui.get_font()
        key = (labels, unit, font)
        cached = _HEADER_LABEL_WIDTHS.get(key)
        if cached is None:
            imgui.push_font(font, CONTROL_LABEL_SIZE * unit)
            try:
                cached = tuple(control_label_extent(imgui.calc_text_size(label)[0], unit) for label in labels)
            finally:
                imgui.pop_font()
            if len(_HEADER_LABEL_WIDTHS) >= 16:
                _HEADER_LABEL_WIDTHS.clear()
            _HEADER_LABEL_WIDTHS[key] = cached
        return cached

    def _draw_studio_mode_bar(self) -> None:
        """Publish the shared top-row geometry before all dependent controls."""
        theme = get_theme()
        unit = header_unit(getattr(self, "screen_scale", .5))
        safe = get_header_content_rect(self, minimum_width=HEADER_MIN_LANE_WIDTH * unit)
        previous_more = bool(getattr(self, "_os_header_more_open", False))
        self._os_header_more_open = False
        self._os_header_control_rects = {}
        history = getattr(self, "history_panel", None)
        scene_mode = bool(getattr(self, "scene_mode", False))
        # Scene mode hides the panel, so its control is not shown as open there.
        history_is_open = bool(getattr(history, "is_open", False)) and not scene_mode if history is not None else False
        # Workbench | Scene is one choice. The current side is shown selected;
        # only the other side is the toggle, so a click never switches back.
        buttons = [
            HeaderControl("##StudioWorkbench" if not scene_mode else "##StudioModeToggle", "panels", "",
                          _T("Workbench"), "workbench" if not scene_mode else "mode", not scene_mode,
                          _T("Restore Workbench"), _T("Current layout") if not scene_mode else _T("Show the side panels again")),
            HeaderControl("##StudioSceneMode" if scene_mode else "##StudioModeToggle", "", "material_symbols/fit_screen",
                          _T("Scene"), "scene" if scene_mode else "mode", scene_mode,
                          _T("Scene Mode"), _T("Current layout") if scene_mode else _T("Hide the side panels and focus on the scene")),
        ]
        if history is not None:
            buttons.append(HeaderControl("##StudioHistory", "", "material_symbols/perm_media", _T("Craft Bench"),
                                         "history", history_is_open, _T("Asset Craft Bench"),
                                         _T("Show or hide the asset panel")))
        if focus_enabled():
            buttons.append(HeaderControl("##StudioFocus", "focus", "", _T("Leave focus"), "focus", False,
                                         _T("Leave focus"), ""))
        label_widths = self._header_label_widths(tuple(button.label for button in buttons), unit)
        # A minimized image editor joins the frame ahead of Workbench, split off by a divider.
        image_edit = getattr(self, "image_edit", None)
        minimized_editor = image_edit if image_edit is not None and image_edit.minimized else None
        layout = os_header_layout(safe, getattr(self, "screen_scale", .5),
                                  component_count=len(buttons), label_widths=label_widths,
                                  leading=1 if minimized_editor is not None else 0)
        self._os_header_layout = layout
        self._os_header_rect = layout["row"]
        self._studio_mode_bar_rect = layout["controls"]
        if layout["controls"] is None:
            return
        x, y, width, bar_height = layout["controls"]
        padding = min(layout["control_padding"], bar_height * .1, width * .1)
        gap = layout["control_gap"]
        height = min(layout["control_size"], bar_height-padding*2, width-padding*2)
        labeled = layout["control_labels"]

        def invoke(key: str) -> None:
            if key == "mode":
                self.toggle_scene_mode()
            elif key == "focus":
                set_focus_enabled(False)
            elif key == "history":
                if history is not None:
                    if hasattr(history, "toggle_display"):
                        history.toggle_display()
                    elif hasattr(history, "toggle_visibility"):
                        history.toggle_visibility()
                    else:
                        history._compact_open = not getattr(history, "_compact_open", False)
            elif key == "spaces":
                spaces = getattr(self, "space_map", None)
                if spaces is not None:
                    if spaces._expanded and spaces._page == "browse":
                        spaces._dismiss()
                    else:
                        spaces._open("browse", layout["controls"])
            elif key == "activity":
                island = getattr(self, "activity_island", None)
                if island is not None:
                    island.expanded = not island.expanded

        def record(key: str) -> None:
            rect = (tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max()))
            self._os_header_control_rects[key] = rect
            if key == "history" and history is not None:
                lo, hi = rect
                history._compact_handle_rect = (lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1])

        imgui.set_next_window_pos((x, y), imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, bar_height), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (padding, padding))
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (gap, 0.0))
        try:
            imgui.begin("##InfHeartOSModeBar", False, _TOOL_BAR_WIN_FLAGS | imgui.WindowFlags.NO_MOVE)
            try:
                draw_list = imgui.get_window_draw_list()
                draw_framed_surface(draw_list, (x,y), (x+width,y+bar_height),
                                    theme=theme, unit=unit, rounding=layout["rounding"])
                if minimized_editor is not None:
                    lo = tuple(imgui.get_cursor_screen_pos())
                    minimized_editor.draw_minimized_in_bar(draw_list, lo, height, y, unit)
                    leading_width = layout["leading_width"]
                    line_x = self._snap_to_pixel(lo[0] + height + (leading_width - height) * .5)
                    inset = bar_height * .28
                    draw_list.add_line((line_x, y + inset), (line_x, y + bar_height - inset),
                                       imgui.get_color_u32(theme.palette.divider), max(1.0, unit))
                    imgui.set_cursor_screen_pos((lo[0] + leading_width, lo[1]))
                if previous_more and not layout["overflow"]:
                    # Resizing back to a full row must not leave a hidden
                    # native popup in the input stack.
                    if imgui.begin_popup("##OSHeaderMore"):
                        imgui.close_current_popup()
                        imgui.end_popup()
                if layout["overflow"]:
                    if control_icon_button("##StudioMore", "more", size=height, unit=unit,
                                           sound_key="switch"):
                        imgui.open_popup("##OSHeaderMore")
                    record("more")
                    draw_text_tooltip(self, _T("More"), (),
                                      anchor=(imgui.get_item_rect_min(), imgui.get_item_rect_max()),
                                      safe_rect=safe, preferred="BELOW", hover_key="studio:more",
                                      hover_delay_ms=250.0, hovered=imgui.is_item_hovered())
                    if imgui.begin_popup("##OSHeaderMore"):
                        self._os_header_more_open = True
                        try:
                            if imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
                                imgui.close_current_popup()
                                self._os_header_more_open = False
                                return
                            extras = []
                            if layout["spaces"] is None:
                                extras.append(HeaderControl("##StudioSpaces", "portal", "", _T("Explore spaces"),
                                                            "spaces", False, "", ""))
                            if layout["activity"] is None:
                                extras.append(HeaderControl("##StudioActivity", "actions", "", _T("Activities"),
                                                            "activity", False, "", ""))
                            for item in (*extras, *buttons):
                                clicked = scene_button(item.ident, item.label, glyph=item.glyph, icon=item.icon,
                                                       size=(220*unit,40*unit), unit=unit, kind="row",
                                                       label_size=layout["title_size"], selected=item.selected,
                                                       sound_key="switch")
                                record(item.key)
                                if clicked:
                                    imgui.close_current_popup()
                                    self._os_header_more_open = False
                                    invoke(item.key)
                        finally:
                            imgui.end_popup()
                else:
                    for index, item in enumerate(buttons):
                        if index:
                            imgui.same_line(0.0, gap)
                        clicked = control_icon_button(
                            item.ident, item.glyph, size=height, unit=unit, icon=item.icon,
                            selected=item.selected, sound_key="switch",
                            label=item.label if labeled else "",
                            width=layout["control_widths"][index] if labeled else None)
                        record(item.key)
                        if clicked:
                            invoke(item.key)
                        if item.key == "history" and history is not None and hasattr(history, "handle_toolbar_drag_hover"):
                            history.handle_toolbar_drag_hover(imgui.get_item_rect_min(), imgui.get_item_rect_max())
                        draw_text_tooltip(self, item.tooltip or item.label, (item.description,) if item.description else (),
                                          anchor=(imgui.get_item_rect_min(), imgui.get_item_rect_max()),
                                          safe_rect=safe, preferred="BELOW", hover_key="studio:"+item.key,
                                          hover_delay_ms=250.0, hovered=imgui.is_item_hovered())
            finally:
                imgui.end()
        finally:
            imgui.pop_style_var(2)
