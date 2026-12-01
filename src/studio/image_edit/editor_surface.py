"""Reusable ImGui shell for exclusive image-editing surfaces.

The AI mask editor and the offline editor grew their own copies of fullscreen,
safe-rect and floating-window ownership.  New editors can use this small
surface base while the existing modes migrate incrementally; the base owns
only lifecycle, geometry and input hit testing, leaving each tool's controls
and canvas independent.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Callable

import bpy
from slimgui import imgui

from ...i18n import _T
from ..gui.app.style_scopes import push_checkbox, push_shell_window
from ..gui.app.themes import get_theme
from ..gui.controls import IconButton, IconButtonStyle, decorated_control_metrics
from ..gui.display_scale import ui_unit
from ..gui.overlay_manager import OverlayLevel
from ..gui.tooltip import draw_item_tooltip
from ..gui.window_bounds import get_viewport_safe_rect
from .fullscreen import ImageEditFullscreen

if TYPE_CHECKING:
    from ..panels.app import AIStudio


_WINDOW_FLAGS = (
    imgui.WindowFlags.NO_TITLE_BAR
    | imgui.WindowFlags.NO_COLLAPSE
    | imgui.WindowFlags.NO_SAVED_SETTINGS
    | imgui.WindowFlags.NO_SCROLLBAR
    | imgui.WindowFlags.NO_SCROLL_WITH_MOUSE
    | imgui.WindowFlags.NO_MOVE
    | imgui.WindowFlags.NO_RESIZE
)

# Keep the identity shown in the local and AI image-editor headers in one
# place.  Both modes represent the same image-editing surface, so their
# leading glyph should not drift when an icon asset is renamed or regenerated.
IMAGE_EDITOR_HEADER_ICON = "generation/image"

# The source-overwrite toggle is part of the shared action group.  Keeping it
# in the same geometry calculation as undo/redo prevents the two edit modes
# from putting the option in different places when the canvas gets narrow.
IMAGE_EDITOR_TOOLBAR_ACTION_WIDTHS = (150.0, 34.0, 34.0, 50.0, 34.0, 58.0, 34.0)
IMAGE_EDITOR_BRUSH_CONTROL_MAX_WIDTHS = (190.0, 155.0, 155.0)
IMAGE_EDITOR_MAGIC_CONTROL_MAX_WIDTHS = (64.0, 220.0)


def begin_image_editor_inspector(identifier: str, size: tuple[float, float], unit: float) -> bool:
    """Keep inspector controls readable and reachable on either overflow axis."""
    style = imgui.get_style()
    width = size[0] if size[0] > 0.0 else imgui.get_content_region_avail()[0]
    content_width = max(220.0 * unit, width - 2.0 * style.window_padding[0] - style.scrollbar_size)
    imgui.set_next_window_content_size((content_width, 0.0))
    return imgui.begin_child(identifier, size,
                             imgui.ChildFlags.BORDERS | imgui.ChildFlags.ALWAYS_USE_WINDOW_PADDING,
                             imgui.WindowFlags.HORIZONTAL_SCROLLBAR)


def image_editor_toolbar_min_width(unit: float, control_height: float, gap: float) -> float:
    """Keep every action and three editable numeric fields usable before scrolling."""
    mode_width = max(128.0 * unit, control_height * 2.6)
    parameters = 240.0 * unit + control_height + gap * 4.0
    return parameters + sum(IMAGE_EDITOR_TOOLBAR_ACTION_WIDTHS) * unit + mode_width + gap * (len(IMAGE_EDITOR_TOOLBAR_ACTION_WIDTHS) + 2)


def draw_image_editor_toolbar_viewport(
    identifier: str,
    unit: float,
    row_height: float,
    draw_content: Callable[[float, float], None],
    layout_rects: dict[str, tuple[float, float, float, float]],
) -> None:
    """Keep controls readable in a horizontally scrollable toolbar viewport."""
    style = imgui.get_style()
    width = max(1.0, imgui.get_content_region_avail()[0])
    origin = tuple(imgui.get_cursor_screen_pos())
    gap = max(4.0 * unit, style.item_spacing[0])
    theme = get_theme()
    padding = max(6.0 * unit, theme.spacing.card_padding[1])
    border = max(1.0, theme.spacing.divider_thickness)
    content_width = max(width, image_editor_toolbar_min_width(unit, decorated_control_metrics()[0], gap)
                        + 2.0 * (padding + border))
    viewport_height = row_height + style.scrollbar_size
    imgui.set_next_window_content_size((content_width, row_height))
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0.0, 0.0))
    try:
        if imgui.begin_child(identifier, (width, viewport_height), imgui.ChildFlags.NONE,
                             imgui.WindowFlags.HORIZONTAL_SCROLLBAR):
            draw_content(content_width, row_height)
        imgui.end_child()
    finally:
        imgui.pop_style_var()
    # The tool rail anchors to the viewport, never to horizontally scrolled content.
    layout_rects["toolbar_top"] = (*origin, width, viewport_height)
    layout_rects["toolbar_viewport"] = (*origin, width, viewport_height)


def draw_image_editor_modify_original_toggle(
    app: "AIStudio",
    value: bool,
    *,
    identifier: str,
    layout_rects: dict[str, tuple[float, float, float, float]] | None = None,
) -> tuple[bool, bool]:
    """Draw the shared opt-in source overwrite toggle used by both editors."""
    label = _T("Modify original")
    scope = push_checkbox(bool(value))
    try:
        changed, checked = imgui.checkbox(f"{label}{identifier}", bool(value))
    finally:
        scope.pop()
    if layout_rects is not None:
        lower = imgui.get_item_rect_min()
        upper = imgui.get_item_rect_max()
        layout_rects["modify_original"] = (
            lower[0],
            lower[1],
            upper[0] - lower[0],
            upper[1] - lower[1],
        )
    draw_item_tooltip(
        app,
        label,
        (_T("Overwrite the source image when applying or saving edits."),),
        hover_key=f"{identifier}:tooltip",
    )
    return bool(changed), bool(checked)


@dataclass(frozen=True)
class ImageEditorToolbarActions:
    """Shared right-side actions and mode hand-off geometry."""

    positions: tuple[tuple[float, float], ...]
    widths: tuple[float, ...]
    gap: float
    mode_origin: tuple[float, float]


def resolve_image_editor_toolbar_actions(
    origin: tuple[float, float],
    content_max_x: float,
    content_width: float,
    mode_width_or_gap: float,
    gap_or_unit: float,
    unit: float | None = None,
) -> ImageEditorToolbarActions:
    """Lay out the source toggle, undo, redo, fit and zoom controls identically."""
    if unit is None:
        # Called as (origin, content_max_x, content_width, gap, unit)
        mode_width = 0.0
        gap = float(mode_width_or_gap)
        resolved_unit = float(gap_or_unit)
    else:
        # Called as (origin, content_max_x, content_width, mode_width, gap, unit)
        mode_width = float(mode_width_or_gap)
        gap = float(gap_or_unit)
        resolved_unit = float(unit)
    toolbar_gap = min(max(0.0, gap), max(0.0, content_width * 0.025))
    # The host scrolls when necessary; shrinking targets makes the numbers and
    # mode hand-off inaccessible at large interface scales.
    widths = tuple(width * resolved_unit for width in IMAGE_EDITOR_TOOLBAR_ACTION_WIDTHS)
    action_gap = toolbar_gap
    group_width = sum(widths) + action_gap * (len(widths) - 1)
    mode_origin = (content_max_x - mode_width, origin[1])
    action_x = (mode_origin[0] - toolbar_gap - group_width) if mode_width > 0.0 else (content_max_x - group_width)
    positions: list[tuple[float, float]] = []
    for width in widths:
        positions.append((action_x, origin[1]))
        action_x += width + action_gap
    return ImageEditorToolbarActions(tuple(positions), widths, toolbar_gap, mode_origin)


def fit_image_editor_toolbar_controls(
    max_widths: tuple[float, ...],
    available_width: float,
    gap: float,
) -> tuple[tuple[float, ...], float]:
    """Fit compact left-side controls without stretching them into empty space."""
    control_gap = max(0.0, gap)
    requested_width = sum(max_widths) + control_gap * max(0, len(max_widths) - 1)
    scale = min(1.0, max(0.0, available_width) / max(requested_width, 1.0))
    return tuple(max(0.001, width * scale) for width in max_widths), control_gap * scale


@dataclass(frozen=True)
class ImageEditorLayout:
    """Shared body geometry for the online and local image editors.

    The outer editor window is intentionally divided into one canvas column,
    one draggable splitter, and one inspector column. Mode-specific controls
    may be painted on top of the canvas (the local Blender-style rail is one example), but they
    must not change the inspector anchor or make the two modes drift apart.
    """

    origin: tuple[float, float]
    body_height: float
    canvas_width: float
    inspector_width: float
    splitter_width: float
    inspector_min_width: float
    inspector_max_width: float
    gap: float
    toolbar_width: float
    top_toolbar_height: float
    bottom_hint_height: float

    @property
    def top_toolbar_rect(self) -> tuple[float, float, float, float]:
        return (*self.origin, self.canvas_width, self.top_toolbar_height)

    @property
    def canvas_rect(self) -> tuple[float, float, float, float]:
        return (*self.origin, self.canvas_width, self.body_height)

    @property
    def inspector_rect(self) -> tuple[float, float, float, float]:
        return (
            self.origin[0] + self.canvas_width + self.splitter_width,
            self.origin[1],
            self.inspector_width,
            self.body_height,
        )

    @property
    def splitter_rect(self) -> tuple[float, float, float, float]:
        return (
            self.origin[0] + self.canvas_width,
            self.origin[1],
            self.splitter_width,
            self.body_height,
        )

    @property
    def toolbar_rect(self) -> tuple[float, float, float, float]:
        """Rect reserved for the shared left tool rail overlay."""
        rail_top = self.origin[1] + self.top_toolbar_height + self.gap
        return (
            self.origin[0],
            rail_top,
            self.toolbar_width,
            max(
                1.0,
                self.body_height
                - self.top_toolbar_height
                - self.gap
                - self.bottom_hint_height,
            ),
        )


@dataclass(frozen=True)
class ImageEditorRailItem:
    """One Blender-style image-editor rail tool."""

    key: str
    icon: str
    label: str
    action: Callable[[], None]
    selected: bool = False
    # Translated by the caller; the hover shows "label (shortcut)" over it.
    shortcut: str = ""
    description: str = ""


def image_editor_rail_metrics(unit: float, available: float) -> tuple[float, float, float]:
    """``(inset, button size, gap)`` of a rail ``available`` wide; drawing and sizing share it."""
    control_height = decorated_control_metrics()[0]
    # Keep the icons comfortably tappable while respecting a compact viewport.
    # The child hosting the rail is intentionally unpadded by the callers; the
    # inset is therefore the single source of optical/hit-target margin.
    inset = max(5.0 * unit, imgui.get_style().item_spacing[0] * 0.35)
    button_size = min(max(56.0 * unit, control_height * 1.08), max(1.0, available - inset * 2.0))
    gap = max(4.0 * unit, imgui.get_style().item_spacing[1])
    return inset, button_size, gap


def image_editor_rail_height(unit: float, available: float, count: int) -> float:
    """Height of a centered rail surface that ends one inset below its last tool."""
    inset, button_size, gap = image_editor_rail_metrics(unit, available)
    return inset * 2.0 + count * button_size + max(0, count - 1) * gap


def draw_image_editor_rail(
    app: "AIStudio",
    *,
    unit: float,
    button_style: IconButtonStyle,
    selected_style: IconButtonStyle,
    identifier_prefix: str,
    tooltip_prefix: str,
    rect_prefix: str,
    item_tooltip_prefix: str | None = None,
    layout_rects: dict[str, tuple[float, float, float, float]],
    items: tuple[ImageEditorRailItem, ...],
) -> None:
    """Draw the shared vertical tool rail used by both image-edit modes.

    Every slot deliberately keeps a visible surface.  A transparent inactive
    slot makes the rail read as a loose column of glyphs (and is especially
    hard to discover against a dark canvas); the secondary theme role already
    provides the correct low-contrast surface and hover state for that slot.
    The selected role remains independent so the active tool keeps its accent
    fill without changing the icon texture or the hit target.
    """
    rail_style = button_style
    rail_selected_style = selected_style
    available = imgui.get_content_region_avail()[0]
    inset, button_size, gap = image_editor_rail_metrics(unit, available)
    x, y = imgui.get_cursor_screen_pos()
    top_toolbar = layout_rects.get("toolbar_top")
    if top_toolbar is not None and top_toolbar[0] > x:
        # A top frame that starts inside this child sets the rail's leading edge.
        x = top_toolbar[0]
    else:
        # Otherwise the buttons sit centered on the rail's own surface, with the
        # same margin above the first one. (The workspace rail is inset from its
        # top frame; pulling it left would clip the button surfaces.)
        x += (available - button_size) * 0.5
        y += inset
    imgui.set_cursor_screen_pos((x, y))
    for item in items:
        imgui.set_cursor_screen_pos((x, y))
        style = rail_selected_style if item.selected else rail_style
        if IconButton(style, f"{identifier_prefix}{item.key}").size(button_size, button_size).render(item.icon):
            item.action()
        layout_rects[f"{rect_prefix}:{item.key}"] = (x, y, button_size, button_size)
        item_hover_key = (
            f"{item_tooltip_prefix}{item.key}"
            if item_tooltip_prefix is not None
            else f"{tooltip_prefix}:{item.key}"
        )
        title = f"{item.label} ({item.shortcut})" if item.shortcut else item.label
        draw_item_tooltip(app, title, (item.description,) if item.description else (), hover_key=item_hover_key)
        y += button_size + gap


def resolve_image_editor_layout(
    origin: tuple[float, float],
    available_width: float,
    available_height: float,
    gap: float,
    unit: float,
    top_toolbar_height: float = 0.0,
    bottom_hint_height: float = 0.0,
    preferred_inspector_width: float | None = None,
) -> ImageEditorLayout:
    """Resolve stable editor columns from the shared outer content rect."""
    body_height = max(1.0, available_height)
    splitter_width = max(8.0 * unit, gap, 1.0)
    min_canvas_width = min(180.0 * unit, max(1.0, available_width * 0.2))
    max_inspector_width = max(
        1.0,
        available_width - splitter_width - min_canvas_width,
    )
    min_inspector_width = min(250.0 * unit, max_inspector_width)
    max_inspector_width = min(640.0 * unit, max_inspector_width)
    default_inspector_width = min(
        400.0 * unit,
        max(250.0 * unit, available_width * 0.36),
    )
    requested_inspector_width = (
        default_inspector_width
        if preferred_inspector_width is None
        else preferred_inspector_width
    )
    inspector_width = min(
        max_inspector_width,
        max(min_inspector_width, requested_inspector_width),
    )
    # The rail is an overlay over the canvas, so giving it a little more room
    # does not steal width from the inspector.  The previous 58–78px range was
    # routinely consumed by inherited child padding, leaving 24–32px buttons.
    # Scale both bounds with the display unit so high-DPI layouts retain the
    # same optical size.
    canvas_width = max(
        1.0,
        available_width - inspector_width - splitter_width,
    )
    toolbar_width = min(canvas_width, 112.0 * unit, max(76.0 * unit, available_width * 0.18))
    return ImageEditorLayout(
        origin=origin,
        body_height=body_height,
        canvas_width=canvas_width,
        inspector_width=inspector_width,
        splitter_width=splitter_width,
        inspector_min_width=min_inspector_width,
        inspector_max_width=max_inspector_width,
        gap=gap,
        toolbar_width=toolbar_width,
        top_toolbar_height=max(0.0, top_toolbar_height),
        bottom_hint_height=max(0.0, bottom_hint_height),
    )


def draw_image_editor_splitter(
    identifier: str,
    layout: ImageEditorLayout,
    inspector_width: float,
    unit: float,
) -> float:
    """Draw the canvas/inspector divider and return its dragged panel width."""
    entry_cursor = imgui.get_cursor_screen_pos()
    x, y, width, height = layout.splitter_rect
    imgui.set_cursor_screen_pos((x, y))
    imgui.invisible_button(identifier, (width, height))
    hovered = imgui.is_item_hovered()
    active = imgui.is_item_active()
    if hovered or active:
        imgui.set_mouse_cursor(imgui.MouseCursor.RESIZE_EW)
    if active and imgui.is_mouse_dragging(imgui.MouseButton.LEFT):
        inspector_width -= float(imgui.get_io().mouse_delta[0])
        inspector_width = min(
            layout.inspector_max_width,
            max(layout.inspector_min_width, inspector_width),
        )

    theme = get_theme()
    color = (
        theme.palette.accent_active
        if active
        else theme.palette.accent_hovered
        if hovered
        else theme.palette.border
    )
    center_x = x + width * 0.5
    inset_y = min(10.0 * unit, height * 0.08)
    imgui.get_window_draw_list().add_line(
        (center_x, y + inset_y),
        (center_x, y + height - inset_y),
        imgui.get_color_u32(color),
        max(1.0, theme.spacing.divider_thickness),
    )
    imgui.set_cursor_screen_pos(entry_cursor)
    return inspector_width


class ImageEditorSurface:
    """Lifecycle and outer layout shared by exclusive editor windows."""

    def __init__(self, app: "AIStudio", window_id: str, owner: str) -> None:
        self.app = app
        self.window_id = window_id
        self.owner = owner
        self.visible = False
        self.rect: tuple[float, float, float, float] | None = None
        self.layout_rects: dict[str, tuple[float, float, float, float]] = {}
        self._close_pending = False
        self._fullscreen = ImageEditFullscreen(self.invalidate_layout)

    @property
    def fullscreen_active(self) -> bool:
        return self._fullscreen.focus_active

    def invalidate_layout(self) -> None:
        """Hook for a canvas to discard fit geometry after a screen change."""

    def activate_surface(self) -> None:
        self.visible = True
        self._close_pending = False
        self._fullscreen.request_enter(self.app.context.window)

    def close_surface(self, *, immediate: bool = False) -> None:
        if not self.visible and not self.fullscreen_active and not self._close_pending:
            return
        self.visible = False
        if immediate:
            self.finish_surface_close()
        elif not self._close_pending:
            self._close_pending = True
            self.app.schedule_action(self.finish_surface_close)

    def finish_surface_close(self, _context: bpy.types.Context | None = None) -> None:
        """Release GPU-backed state after the current ImGui frame is rendered."""
        if self.visible:
            self._close_pending = False
            return
        self._close_pending = False
        self._fullscreen.request_exit()

    def hit_test(self, _position: tuple[float, float] | None) -> bool:
        return self.visible

    def draw_surface(self, draw_body: Callable[[float], None]) -> None:
        """Draw a themed, safe-rect floating window around ``draw_body``."""
        self.rect = None
        self.layout_rects = {}
        if not self.visible:
            return
        unit = ui_unit(self.app.screen_scale)
        safe = get_viewport_safe_rect(
            self.app.screen_width,
            self.app.screen_height,
            self.app.screen_scale,
        )
        if safe.width <= 1.0 or safe.height <= 1.0:
            return
        theme = get_theme()
        margin = max(8.0 * unit, min(theme.spacing.window_padding))
        imgui.set_next_window_pos((safe.x_min + margin, safe.y_min + margin), imgui.Cond.ALWAYS)
        imgui.set_next_window_size(
            (max(1.0, safe.width - 2.0 * margin), max(1.0, safe.height - 2.0 * margin)),
            imgui.Cond.ALWAYS,
        )
        scope = push_shell_window()
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, theme.spacing.panel_padding)
        try:
            opened = imgui.begin(self.window_id, False, _WINDOW_FLAGS)[0]
            if not opened:
                imgui.end()
                return
            try:
                x, y = imgui.get_window_pos()
                width, height = imgui.get_window_size()
                self.rect = (x, y, width, height)
                self.app.overlay_manager.register_current_window(
                    level=OverlayLevel.FLOATING,
                    owner=self.owner,
                )
                draw_body(unit)
            finally:
                imgui.end()
        finally:
            imgui.pop_style_var()
            scope.pop()
