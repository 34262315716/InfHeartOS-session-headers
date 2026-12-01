from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeVar

from .viewport_regions import get_chrome_insets

if TYPE_CHECKING:
    from ..panels.app import AIStudio

LayoutValue = TypeVar("LayoutValue")
_LAYOUT_CACHE_ATTR = "_layout_frame_cache"


@dataclass(frozen=True)
class ViewportSafeRect:
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    @property
    def width(self) -> float:
        return max(0.0, self.x_max - self.x_min)

    @property
    def height(self) -> float:
        return max(0.0, self.y_max - self.y_min)


def _layout_frame_key(app: "AIStudio | None") -> tuple | None:
    """Key for geometry reuse inside one draw frame; None outside a frame.

    The App publishes ``layout_frame`` only while its draw callbacks run, so
    event handling and test hosts always recompute. Panel widths and the
    shared margins can be dragged mid-frame and therefore join the key.
    """
    if app is None:
        return None
    frame = app.__dict__.get("layout_frame")
    if frame is None:
        return None
    margins = getattr(app, "panel_margins", None)
    return (
        frame,
        getattr(getattr(app, "studio_shell", None), "_width", None),
        getattr(getattr(app, "history_panel", None), "_width", None),
        getattr(margins, "margin_top", None),
        getattr(margins, "margin_bottom", None),
    )


def _frame_cached(app: "AIStudio | None", key: tuple, compute: Callable[[], LayoutValue]) -> LayoutValue:
    """Compute ``key`` once per draw frame; recompute every call outside a frame."""
    frame_key = _layout_frame_key(app)
    if frame_key is None:
        return compute()
    cached = app.__dict__.get(_LAYOUT_CACHE_ATTR)
    if cached is None or cached[0] != frame_key:
        cached = (frame_key, {})
        app.__dict__[_LAYOUT_CACHE_ATTR] = cached
    values = cached[1]
    if key not in values:
        values[key] = compute()
    return values[key]


@dataclass(frozen=True)
class WorkbenchPanelBudget:
    """Resolved logical widths; preferred widths are never overwritten by this."""

    left_width: float
    right_width: float
    sidebar_width: float
    scene_width: float
    compact: bool = False
    recovery_width: float = 0.0
    yielded: bool = False


def workbench_panel_budget(
    available_width: float,
    *,
    screen_scale: float = 1.0,
    left_width: float = 540.0,
    right_width: float = 540.0,
    left_min: float = 400.0,
    right_min: float = 300.0,
    sidebar_width: float = 120.0,
    compact_open: bool = False,
) -> WorkbenchPanelBudget:
    """Budget both edges together before any window draws.

    Preserve at least 280 physical pixels for scene interaction where possible.
    When two readable panels do not fit, show one and retain a recovery handle.
    A smaller host reduces only geometry; it never changes font scale or saves
    the constrained widths as the user's preferred sizes.
    """
    available = max(0.0, float(available_width))
    scale = max(0.1, float(screen_scale))
    left = max(0.0, float(left_width))
    right = max(0.0, float(right_width))
    left_floor = min(left, max(0.0, left_min))
    right_floor = min(right, max(0.0, right_min))
    sidebar = max(0.0, sidebar_width) if right > 0.0 else 0.0
    scene = min(available * 0.5, max(280.0 / scale, available * 0.24))
    if available >= left_floor + right_floor + sidebar + scene:
        shortage = max(0.0, left + right + sidebar + scene - available)
        flexible = left - left_floor + right - right_floor
        if shortage and flexible:
            fraction = min(1.0, shortage / flexible)
            left -= (left - left_floor) * fraction
            right -= (right - right_floor) * fraction
        return WorkbenchPanelBudget(left, right, sidebar, available - left - right - sidebar)

    recovery = min(52.0, available * 0.12)
    active_floor = right_floor + sidebar if compact_open else left_floor
    # Extremely small split editors cannot contain a full business panel and
    # the normal scene minimum. Keep a bounded scene strip and scroll content.
    scene = min(scene, max(available * 0.24, available - active_floor - recovery))
    panel_budget = max(0.0, available - scene - recovery)
    if compact_open and right > 0.0:
        sidebar = min(sidebar, panel_budget * 0.4)
        right = min(right, max(0.0, panel_budget - sidebar))
        return WorkbenchPanelBudget(0.0, right, sidebar,
                                    available - right - sidebar - recovery, True, recovery)
    left = min(left, panel_budget)
    return WorkbenchPanelBudget(left, 0.0, 0.0,
                                available - left - recovery, True, recovery)


def get_workbench_panel_budget(app: "AIStudio") -> WorkbenchPanelBudget:
    return _frame_cached(app, ("budget",), lambda: _resolve_workbench_panel_budget(app))


def _resolve_workbench_panel_budget(app: "AIStudio") -> WorkbenchPanelBudget:
    """Budget both edge panels from their preferred widths and the safe viewport."""
    safe = get_viewport_safe_rect(app.screen_width, app.screen_height, app.screen_scale)
    shell = getattr(app, "studio_shell", None)
    history = getattr(app, "history_panel", None)
    sidebar = getattr(app, "sidebar_panel", None)

    def preferred(panel):
        if panel is None or not getattr(panel, "visible", True):
            return 0.0
        value = getattr(panel, "_width", None)
        return float(value if value is not None else getattr(panel, "width", 0.0))

    temporary = app.__dict__.get("right_panel_yield")
    if temporary is not None and temporary.hidden:
        recovery = min(52.0, safe.width * 0.12)
        left = workbench_panel_budget(
            max(0.0, safe.width - recovery), screen_scale=app.screen_scale,
            left_width=preferred(shell), right_width=0.0,
            left_min=float(getattr(shell, "_min_width", 400.0)), sidebar_width=0.0,
        )
        return WorkbenchPanelBudget(left.left_width, 0.0, 0.0,
                                    max(0.0, safe.width - left.left_width - recovery),
                                    True, recovery, True)
    return workbench_panel_budget(
        safe.width,
        screen_scale=app.screen_scale,
        left_width=preferred(shell),
        right_width=preferred(history),
        left_min=float(getattr(shell, "_min_width", 400.0)),
        right_min=float(getattr(history, "_min_width", 300.0)),
        sidebar_width=(float(getattr(sidebar, "scene_content_inset", 0.0))
                       if getattr(sidebar, "visible", True) else 0.0),
        compact_open=(bool(getattr(history, "_compact_open", False))
                      or bool(temporary is not None and temporary.manual_open)),
    )


def reset_workbench_layout(app: "AIStudio") -> None:
    """Restore runtime recommendations without touching task or draft state."""
    for name in ("studio_shell", "history_panel"):
        panel = getattr(app, name, None)
        if panel is not None:
            panel._width = 540.0
    history = getattr(app, "history_panel", None)
    if history is not None:
        history._compact_open = False
        history._compact_hover_started = None
        history._hidden = False
    margins = getattr(app, "panel_margins", None)
    if margins is not None:
        margins.margin_top = margins.margin_bottom = 20.0


def compact_panel_drag_hover(
    opened: bool, *, hovered: bool, dragging: bool,
    now: float, started: float | None,
) -> tuple[bool, float | None]:
    """Switch the destination after a deliberate half-second drag hover."""
    if not dragging or not hovered:
        return opened, None
    if started is None:
        return opened, now
    if now - started >= 0.5:
        return not opened, None
    return opened, started


# Reference geometry for the user-status palette supplied by the UI design.
# The panel itself is drawn procedurally; these values only reserve its space.
USER_STATUS_BAR_REFERENCE_WIDTH = 473.0
USER_STATUS_BAR_REFERENCE_HEIGHT = 105.0
# The supplied status-bar artwork is intended as a large HUD, not a compact
# panel header.  Render it at 1.2x reference scale and only reduce it when the
# actual viewport cannot contain it.
USER_STATUS_BAR_DISPLAY_SCALE = 1.2
# A narrow breathing line keeps the two independent windows visually attached
# without allowing their borders to touch or z-fight.
USER_STATUS_BAR_GAP = 4.0


def user_status_bar_width(panel_width: float, available_width: float | None = None) -> float:
    """Keep the HUD at its readable reference size instead of shrinking with the panel.

    The status palette is a fixed-format game HUD.  Shrinking it to the asset
    panel's width makes the 16px labels unreadable as soon as the panel is
    resized.  Only a genuinely narrower viewport is allowed to scale it down.
    ``panel_width`` remains an input so callers can disable the palette when a
    zero-width host surface is being measured.
    """
    if float(panel_width) <= 0.0:
        return 0.0
    width = USER_STATUS_BAR_REFERENCE_WIDTH * USER_STATUS_BAR_DISPLAY_SCALE
    if available_width is not None:
        width = min(width, max(0.0, float(available_width)))
    return width


def user_status_bar_total_height(
    panel_width: float,
    available_width: float | None = None,
) -> float:
    """Return the fixed-format status palette height plus its gap."""
    width = user_status_bar_width(panel_width, available_width)
    if width <= 0.0:
        return 0.0
    scale = width / USER_STATUS_BAR_REFERENCE_WIDTH
    return USER_STATUS_BAR_REFERENCE_HEIGHT * scale + USER_STATUS_BAR_GAP


def _status_bar_offset(app: "AIStudio | None", panel_width: float) -> float:
    return _frame_cached(app, ("status_offset", panel_width), lambda: _resolve_status_bar_offset(app, panel_width))


def _resolve_status_bar_offset(app: "AIStudio | None", panel_width: float) -> float:
    """Resolve the optional status palette reservation without hard coupling.

    Layout tests and host surfaces that do not create the palette retain the
    legacy geometry.  The live AIStudio app exposes ``user_status_bar`` and
    therefore reserves the same amount for both edge layouts.
    """
    status_bar = getattr(app, "user_status_bar", None) if app is not None else None
    if status_bar is None or not getattr(status_bar, "visible", True):
        return 0.0
    if getattr(app, "studio_shell", None) is not None and getattr(app, "history_panel", None) is not None:
        panel_width = get_workbench_panel_budget(app).right_width
        if panel_width <= 0.0:
            return 0.0
    can_reserve = getattr(status_bar, "can_reserve", None)
    if callable(can_reserve) and not can_reserve(app, panel_width):
        return 0.0
    safe = get_viewport_safe_rect(
        app.screen_width,
        app.screen_height,
        app.screen_scale,
        area_origin=True,
    )
    return user_status_bar_total_height(panel_width, safe.width)


def _effective_top_margin(
    app: "AIStudio | None",
    margin_top: float,
    panel_width: float,
) -> tuple[float, float]:
    offset = _status_bar_offset(app, panel_width)
    return max(0.0, float(margin_top) - offset), offset


def get_viewport_safe_rect(
    screen_width: float,
    screen_height: float,
    screen_scale: float,
    *,
    extra_right_px: float = 0.0,
    area_origin: bool = False,
) -> ViewportSafeRect:
    """视口安全区：四边均退让 WINDOW 区域上实际可见的 chrome region。

    T/N 面板、标题栏、资产架等 overlap region 后绘于 ImGui 画布之上，画进
    chrome 的内容会被遮挡；因此按 ``get_chrome_insets()`` 的实际几何四边退让，
    不再假设 T 左/N 右/标题栏顶。``area_origin`` 仅为兼容保留，两种取值返回
    相同矩形。
    """
    scale = max(screen_scale, 1e-6)
    insets = get_chrome_insets()
    return ViewportSafeRect(
        x_min=insets.left / scale,
        y_min=insets.top / scale,
        # 右边界始终以 WINDOW 区域右侧计算
        x_max=screen_width - (insets.right + extra_right_px) / scale,
        # 与 history_panel_layout 一致：底边 = screen_height - bottom（ImGui 原点在 WINDOW 区域顶部）
        y_max=screen_height - insets.bottom / scale,
    )


def above_rect(
    safe: ViewportSafeRect,
    rect: tuple[float, float, float, float] | None,
    *,
    gap: float,
    min_height: float,
) -> ViewportSafeRect:
    """``safe`` ending ``gap`` above ``rect`` (x, y, w, h), when that leaves ``min_height``.

    A window opened from a bottom control row stays above it, so the control
    that opened the window can close it again.
    """
    if rect is None:
        return safe
    bottom = min(safe.y_max, rect[1] - gap)
    if bottom - safe.y_min < min_height:
        return safe
    return ViewportSafeRect(x_min=safe.x_min, y_min=safe.y_min, x_max=safe.x_max, y_max=bottom)


def clamp_pos(
    pos: tuple[float, float],
    size: tuple[float, float],
    safe: ViewportSafeRect,
) -> tuple[float, float]:
    win_w, win_h = size
    max_x = max(safe.x_min, safe.x_max - win_w)
    max_y = max(safe.y_min, safe.y_max - win_h)
    return (
        min(max(pos[0], safe.x_min), max_x),
        min(max(pos[1], safe.y_min), max_y),
    )


def get_scene_content_rect(app: "AIStudio") -> ViewportSafeRect:
    """Unobscured rectangular host for scene content and floating panels."""
    return _scene_content_rect(app)


def get_header_content_rect(app: "AIStudio", *, minimum_width: float) -> ViewportSafeRect:
    """Use the lane beside the account HUD before moving the header below it."""
    return _scene_content_rect(app, header_min_width=max(1.0, minimum_width))


def _scene_content_rect(app: "AIStudio", *, header_min_width: float = 0.0) -> ViewportSafeRect:
    return _frame_cached(app, ("scene", header_min_width),
                         lambda: _resolve_scene_content_rect(app, header_min_width))


def _resolve_scene_content_rect(app: "AIStudio", header_min_width: float) -> ViewportSafeRect:
    """Reserve live workbench geometry before its windows have drawn this frame.

    Hidden scene-mode windows retain their preferred widths, so their previous
    rectangles must never constrain scene mode. In workbench mode predict the
    anchored layouts from those widths; stored draw rectangles can be empty on
    restore or stale during a resize/entrance transition.
    """
    safe = get_viewport_safe_rect(app.screen_width, app.screen_height, app.screen_scale)
    if getattr(app, "scene_mode", False):
        return safe
    margins = getattr(app, "panel_margins", None)
    margin_top = float(getattr(margins, "margin_top", 20.0))
    margin_bottom = float(getattr(margins, "margin_bottom", 20.0))
    left, right = safe.x_min, safe.x_max
    budget = get_workbench_panel_budget(app)
    if budget.compact and not header_min_width:
        if budget.right_width > 0.0:
            left += budget.recovery_width
        else:
            right -= budget.recovery_width
    history = getattr(app, "history_panel", None)
    history_width = 0.0
    for panel, is_left in ((getattr(app, "studio_shell", None), True), (history, False)):
        if panel is None or not getattr(panel, "visible", True):
            continue
        width = budget.left_width if is_left else budget.right_width
        if width <= 0.0:
            continue
        rect = None
        if width > 0.0:
            layout = tool_panel_layout if is_left else history_panel_layout
            rect = layout(
                app, panel_width=width, margin_top=margin_top,
                margin_bottom=margin_bottom,
                min_height=float(getattr(panel, "min_height", getattr(panel, "_min_height", 0.0))),
            )
        else:
            rect = getattr(panel, "win_rect" if is_left else "window_rect", None)
            if rect is None:
                rect = getattr(panel, "_window_rect", None)
        if rect is None or rect[2] <= 0.0 or rect[3] <= 0.0:
            continue
        if is_left:
            left = max(left, rect[0] + rect[2])
        else:
            history_width = rect[2]
            right = min(right, rect[0])
            sidebar = getattr(app, "sidebar_panel", None)
            if sidebar is not None and getattr(sidebar, "visible", True):
                inset = budget.sidebar_width
                if inset > 0.0:
                    right -= inset
                else:
                    sidebar_rect = getattr(sidebar, "win_rect", None)
                    if sidebar_rect is not None and sidebar_rect[2] > 0.0 and sidebar_rect[3] > 0.0:
                        right = min(right, sidebar_rect[0])
    left, right = max(safe.x_min, min(left, safe.x_max)), max(safe.x_min, min(right, safe.x_max))
    if right <= left:
        # No unobscured central column remains. Keep a finite on-screen host;
        # essential recovery controls are submitted after business windows.
        width = min(320.0, safe.width)
        left = safe.x_min + (safe.width - width) * 0.5
        right = left + width
    top = safe.y_min
    status = getattr(app, "user_status_bar", None)
    if status is not None and getattr(status, "visible", True):
        can_reserve = getattr(status, "can_reserve", None)
        if not callable(can_reserve) or can_reserve(app, history_width):
            layout = getattr(status, "layout", None)
            rect = layout(app) if callable(layout) else getattr(status, "window_rect", None)
            if rect is None:
                rect = getattr(status, "_window_rect", None)
            if rect is not None:
                x, y, width, height = rect
                if width > 0.0 and height > 0.0 and x < right and x + width > left:
                    lane_right = min(right, x - USER_STATUS_BAR_GAP)
                    if header_min_width > 0.0 and lane_right - left >= header_min_width:
                        right = lane_right
                    else:
                        top = max(top, min(y + height + USER_STATUS_BAR_GAP, safe.y_max - 1.0))
    return ViewportSafeRect(left, top, right, safe.y_max)


def clamp_size(
    pos: tuple[float, float],
    size: tuple[float, float],
    safe: ViewportSafeRect,
    *,
    min_size: tuple[float, float] = (0.0, 0.0),
) -> tuple[tuple[float, float], tuple[float, float]]:
    # Minimum size is a preference, never permission to draw outside the host.
    min_w = min(max(0.0, min_size[0]), safe.width)
    min_h = min(max(0.0, min_size[1]), safe.height)
    pos_x, pos_y = clamp_pos(pos, (min_w, min_h), safe)
    max_w = min(safe.width, max(min_w, safe.x_max - pos_x))
    max_h = min(safe.height, max(min_h, safe.y_max - pos_y))
    win_w = min(max(size[0], min_w), max_w)
    win_h = min(max(size[1], min_h), max_h)
    clamped_pos = clamp_pos((pos_x, pos_y), (win_w, win_h), safe)
    return clamped_pos, (win_w, win_h)


def content_height(
    screen_height: float,
    screen_scale: float,
) -> float:
    """与历史面板相同：可用垂直高度 = 视口高 - 顶部 chrome - 底部 chrome。"""
    scale = max(screen_scale, 1e-6)
    insets = get_chrome_insets()
    return max(0.0, screen_height - (insets.top + insets.bottom) / scale)


def center_pos_in_safe(
    size: tuple[float, float],
    safe: ViewportSafeRect,
) -> tuple[float, float]:
    win_w, win_h = size
    return (
        safe.x_min + max(0.0, safe.width - win_w) * 0.5,
        safe.y_min + max(0.0, safe.height - win_h) * 0.5,
    )


class SharedPanelMargins:
    """左右两个面板共享的上下边距，使二者高度保持一致（宽度各自独立）。"""

    def __init__(self, margin_top: float = 20.0, margin_bottom: float = 20.0):
        self.margin_top = margin_top
        self.margin_bottom = margin_bottom

    def vertical_budget(self, app: "AIStudio", min_height: float) -> float:
        scale = max(app.screen_scale, 1e-6)
        insets = get_chrome_insets()
        vertical = (insets.top + insets.bottom) / scale
        return max(0.0, app.screen_height - vertical - min_height)

    def apply_top(self, app: "AIStudio", delta_y: float, min_height: float) -> None:
        budget = self.vertical_budget(app, min_height)
        max_top = max(0.0, budget - self.margin_bottom)
        self.margin_top = max(0.0, min(self.margin_top + delta_y, max_top))
        self._save(app)

    def apply_bottom(self, app: "AIStudio", delta_y: float, min_height: float) -> None:
        budget = self.vertical_budget(app, min_height)
        max_bottom = max(0.0, budget - self.margin_top)
        self.margin_bottom = max(0.0, min(self.margin_bottom - delta_y, max_bottom))
        self._save(app)

    def _save(self, app: "AIStudio") -> None:
        pref = getattr(getattr(app, "studio_shell", None), "_pref", None)
        if pref is not None:
            pref.studio_panel_margin_top = self.margin_top
            pref.studio_panel_margin_bottom = self.margin_bottom


def tool_panel_layout(
    app: "AIStudio",
    *,
    panel_width: float,
    margin_top: float,
    margin_bottom: float,
    min_height: float = 0.0,
    extra_left_px: float = 0.0,
) -> tuple[float, float, float, float]:
    """生成面板贴左缘布局：退让左侧全部可见 chrome（无论是 T 面板还是翻转到
    左侧的 N 面板，同侧堆叠时按总宽退让），返回 x, y, w, h。"""
    return _frame_cached(
        app, ("tool", panel_width, margin_top, margin_bottom, min_height, extra_left_px),
        lambda: _resolve_tool_panel_layout(
            app, panel_width=panel_width, margin_top=margin_top, margin_bottom=margin_bottom,
            min_height=min_height, extra_left_px=extra_left_px,
        ),
    )


def _resolve_tool_panel_layout(
    app: "AIStudio",
    *,
    panel_width: float,
    margin_top: float,
    margin_bottom: float,
    min_height: float,
    extra_left_px: float,
) -> tuple[float, float, float, float]:
    """Uncached left-edge layout; same parameters as ``tool_panel_layout``."""
    scale = max(app.screen_scale, 1e-6)
    insets = get_chrome_insets()
    top = insets.top / scale
    bottom = insets.bottom / scale
    gap = extra_left_px / scale
    if getattr(app, "studio_shell", None) is not None and getattr(app, "history_panel", None) is not None:
        panel_width = get_workbench_panel_budget(app).left_width

    effective_margin_top, _status_offset = _effective_top_margin(
        app,
        margin_top,
        panel_width,
    )

    panel_x = insets.left / scale + gap
    # The left panel moves into the released top margin when the status
    # palette is present; this keeps the shared margin model intact.
    panel_y = top + effective_margin_top
    panel_h = app.screen_height - top - bottom - effective_margin_top - margin_bottom
    panel_h = max(min_height, panel_h)

    safe = get_viewport_safe_rect(
        app.screen_width,
        app.screen_height,
        app.screen_scale,
        area_origin=True,
    )
    panel_x, panel_y = clamp_pos(
        (panel_x, panel_y), (min(panel_width, safe.width), min(panel_h, safe.height)), safe,
    )
    (panel_x, panel_y), (panel_width, panel_h) = clamp_size(
        (panel_x, panel_y),
        (panel_width, panel_h),
        safe,
    )
    return panel_x, panel_y, panel_width, panel_h


def history_panel_layout(
    app: "AIStudio",
    *,
    panel_width: float,
    margin_top: float,
    margin_bottom: float,
    min_height: float = 0.0,
    extra_right_px: float = 0.0,
) -> tuple[float, float, float, float]:
    """历史面板贴右缘布局：退让右侧全部可见 chrome（无论是 N 面板还是翻转到
    右侧的 T 面板，同侧堆叠时按总宽退让），返回 x, y, w, h。

    When the live app exposes a user-status palette, its height is reserved
    above this panel while the shared left-panel top margin is released by the
    same amount.  This keeps both edge panels on one bottom baseline.

    折叠 region 的展开箭头不再用留白避让: Studio modal 按 Blender
    action-zone 矩形识别命中，并把完整原生点击链交还给 Blender。
    """
    return _frame_cached(
        app, ("history", panel_width, margin_top, margin_bottom, min_height, extra_right_px),
        lambda: _resolve_history_panel_layout(
            app, panel_width=panel_width, margin_top=margin_top, margin_bottom=margin_bottom,
            min_height=min_height, extra_right_px=extra_right_px,
        ),
    )


def _resolve_history_panel_layout(
    app: "AIStudio",
    *,
    panel_width: float,
    margin_top: float,
    margin_bottom: float,
    min_height: float,
    extra_right_px: float,
) -> tuple[float, float, float, float]:
    """Uncached right-edge layout; same parameters as ``history_panel_layout``."""
    scale = max(app.screen_scale, 1e-6)
    insets = get_chrome_insets()
    top = insets.top / scale
    bottom = insets.bottom / scale
    gap = extra_right_px / scale
    if getattr(app, "studio_shell", None) is not None and getattr(app, "history_panel", None) is not None:
        panel_width = get_workbench_panel_budget(app).right_width

    effective_margin_top, status_offset = _effective_top_margin(
        app,
        margin_top,
        panel_width,
    )

    history_x = app.screen_width - insets.right / scale - gap - panel_width
    history_y = top + effective_margin_top + status_offset
    history_h = (
        app.screen_height
        - top
        - bottom
        - effective_margin_top
        - status_offset
        - margin_bottom
    )
    history_h = max(min_height, history_h)

    safe = get_viewport_safe_rect(
        app.screen_width,
        app.screen_height,
        app.screen_scale,
        extra_right_px=extra_right_px,
        area_origin=False,
    )
    history_x, history_y = clamp_pos(
        (history_x, history_y), (min(panel_width, safe.width), min(history_h, safe.height)), safe,
    )
    (history_x, history_y), (panel_width, history_h) = clamp_size(
        (history_x, history_y),
        (panel_width, history_h),
        safe,
    )
    return history_x, history_y, panel_width, history_h
