from __future__ import annotations

import time
from dataclasses import dataclass
from math import isfinite

import bpy


_region_cache: dict[tuple[int, str, str], tuple[float, int]] = {}
_chrome_insets_cache: dict[tuple[int, int], tuple[float, "ViewportChromeInsets"]] = {}
_toggle_rect_cache: dict[
    tuple[int, int, bool, bool, bool],
    tuple[
        float,
        tuple[tuple[str, tuple[float, float, float, float], bool], ...],
    ],
] = {}
_REGION_TTL = 0.05
_REGION_VISIBILITY_PROPERTIES = {
    "TOOLS": "show_region_toolbar",
    "UI": "show_region_ui",
    "HEADER": "show_region_header",
}

# Blender ED_area_headersize(): HEADERY(26) * UI_SCALE_FAC.
_HEADERY = 26.0


def _rna_pointer_key(value) -> int:
    """Stable Blender RNA identity with a test-double fallback."""
    if value is None:
        return 0
    try:
        return int(value.as_pointer())
    except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
        return id(value)


def _region_size(region_type: str, *, attr: str = "width") -> int:
    area = bpy.context.area
    if area is None:
        return 0
    key = (area.as_pointer(), region_type, attr)
    now = time.perf_counter()
    hit = _region_cache.get(key)
    if hit is not None and now - hit[0] < _REGION_TTL:
        return hit[1]
    value = 0
    for region in area.regions:
        if region.type == region_type:
            value = int(getattr(region, attr))
            break
    _region_cache[key] = (now, value)
    return value


def get_tool_panel_width() -> int:
    return _region_size("TOOLS", attr="width")


def get_sidebar_width() -> int:
    return _region_size("UI", attr="width")


def sidebar_is_expanded(area: bpy.types.Area | None) -> bool:
    """Whether the owning View3D's N region can display panel content.

    Clicking the active category tab leaves ``show_region_ui`` true and keeps
    a nonzero tab strip. Match Blender 5.0–5.2's ED_region_panels_draw width
    check, rather than treating that strip as an expanded sidebar.
    """
    if area is None:
        return False
    try:
        if area.type != "VIEW_3D" or not area.spaces.active.show_region_ui:
            return False
        preferences = bpy.context.preferences
        compact_tabs = (bpy.app.version >= (5, 2, 0)
                        and preferences.system.show_panel_tabs_compact)
        # UI_PANEL_CATEGORY_MIN_WIDTH + PANEL_MIN_DRAW_WIDTH, in Blender's
        # logical units (UI_interface_c.hh / editors/screen/area.cc).
        minimum_content_width = (32.0 if compact_tabs else 26.0) + 20.0
        ui_scale = float(preferences.system.ui_scale)
        for region in area.regions:
            if region.type != "UI" or region.width <= 1 or region.height <= 1:
                continue
            # The sidebar's vertical View2D mask spans its region. Mapping its
            # last pixel recovers cur-height/(mask-height+1), including Ctrl-MMB
            # panel zoom. Region Overlap and left/right alignment do not matter.
            bottom = region.view2d.region_to_view(0, 0)[1]
            top = region.view2d.region_to_view(0, region.height - 1)[1]
            aspect = abs(top - bottom) / region.height
            if not isfinite(aspect) or aspect <= 0.0:
                aspect = 1.0  # View2D can be uninitialized on the first draw.
            return region.width >= minimum_content_width * ui_scale / aspect
        return False
    except (AttributeError, ReferenceError, RuntimeError):
        return False


def floating_region_at(area: bpy.types.Area | None, window_region: bpy.types.Region | None,
                       x: float, y: float) -> bool:
    """Whether window position ``(x, y)`` lies on a floating region over ``window_region``.

    Blender draws floating regions, such as the Adjust Last Operation panel
    (HUD), after the WINDOW region, so they cover every Studio surface below.
    Hiding the HUD zeroes its origin but keeps its old size until the next
    layout, so a region at the window origin or outside the WINDOW region is
    not visible.
    """
    if area is None or window_region is None:
        return False
    try:
        win_x1, win_y1 = int(window_region.x), int(window_region.y)
        win_x2, win_y2 = win_x1 + int(window_region.width), win_y1 + int(window_region.height)
        for region in area.regions:
            if region.type != "HUD" and region.alignment != "FLOAT":
                continue
            rx, ry, width, height = int(region.x), int(region.y), int(region.width), int(region.height)
            if width <= 1 or height <= 1 or (rx == 0 and ry == 0):
                continue
            if rx >= win_x2 or rx + width <= win_x1 or ry >= win_y2 or ry + height <= win_y1:
                continue
            if rx <= x < rx + width and ry <= y < ry + height:
                return True
    except (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError):
        return False
    return False


def get_sidebar_insets() -> tuple[int, int]:
    """Return visible UI-region insets as ``(left, right)`` in window pixels.

    Legacy name kept for compatibility; values come from the geometric chrome
    insets, so a sidebar laid out outside the WINDOW rect (Region Overlap
    disabled) correctly contributes zero.
    """
    left = 0
    right = 0
    for entry in get_chrome_insets().contributions:
        if entry.region_type != "UI":
            continue
        if entry.side == "LEFT":
            left += entry.extent
        elif entry.side == "RIGHT":
            right += entry.extent
    return left, right


@dataclass(frozen=True)
class ChromeContribution:
    """One region's share of a chrome inset, in window pixels."""

    region_type: str  # "TOOLS" / "UI" / "HEADER" / "TOOL_HEADER" / ...
    side: str  # "LEFT" / "RIGHT" / "TOP" / "BOTTOM"
    extent: int


@dataclass(frozen=True)
class ViewportChromeInsets:
    """Four-sided chrome insets of the WINDOW region, in window pixels.

    ``top`` corresponds to the WINDOW rect's ymax side (the ImGui origin sits
    at the WINDOW region's top-left corner). Values are raw window pixels;
    callers divide by their own UI scale.
    """

    left: int = 0
    right: int = 0
    top: int = 0
    bottom: int = 0
    contributions: tuple[ChromeContribution, ...] = ()


_ZERO_INSETS = ViewportChromeInsets()

# alignment -> shrink axis; the side is decided geometrically so stale or
# flipped alignment values cannot pick the wrong edge.
_ALIGNMENT_AXIS = {"LEFT": "X", "RIGHT": "X", "TOP": "Y", "BOTTOM": "Y"}
# Floating and split regions never carve edge chrome off the WINDOW rect.
_NON_CHROME_ALIGNMENTS = {"FLOAT", "QUAD_SPLIT", "HORIZONTAL_SPLIT", "VERTICAL_SPLIT"}


def _region_axis(region, width: int, height: int) -> str | None:
    alignment = str(getattr(region, "alignment", "") or "").upper()
    axis = _ALIGNMENT_AXIS.get(alignment)
    if axis is not None:
        return axis
    if alignment in _NON_CHROME_ALIGNMENTS:
        return None
    # Geometric fallback when alignment is missing: side panels are tall,
    # headers/shelves are wide.
    return "X" if height >= width else "Y"


def _compute_chrome_insets(area, window_region) -> ViewportChromeInsets:
    """RNA port of Blender's ``region_visible_rect_calc`` (screen/area.cc).

    Walk ``area.regions`` in regionbase order and progressively shrink the
    WINDOW rect by every visible region that overlaps it: the region's
    alignment picks the shrink axis, a Blender-identical ``< 2`` px edge-snap
    test picks the side. Same-side stacks (``region_overlap_fix`` translates
    the later region inward, which then snaps to the already-shrunk edge),
    flipped headers, bottom shelves, hidden regions (zero-size strips) and
    non-overlap layouts (Region Overlap off / opaque header themes lay chrome
    outside the WINDOW rect, so nothing intersects) all fall out of the
    geometry; no region type is bound to a fixed edge.
    """
    win_x1 = int(window_region.x)
    win_y1 = int(window_region.y)
    win_x2 = win_x1 + int(window_region.width) - 1
    win_y2 = win_y1 + int(window_region.height) - 1
    x1, y1, x2, y2 = win_x1, win_y1, win_x2, win_y2

    contributions: list[ChromeContribution] = []
    for region in area.regions:
        if region.type == "WINDOW":
            continue
        width = int(getattr(region, "width", 0))
        height = int(getattr(region, "height", 0))
        if width <= 1 or height <= 1:
            continue  # hidden / too-small regions collapse to zero-size strips
        rx1 = int(region.x)
        ry1 = int(region.y)
        rx2 = rx1 + width - 1
        ry2 = ry1 + height - 1
        if rx1 > x2 or rx2 < x1 or ry1 > y2 or ry2 < y1:
            continue  # outside the remaining rect: not an overlapping region
        axis = _region_axis(region, width, height)
        if axis == "X":
            if abs(rx1 - x1) < 2:
                contributions.append(
                    ChromeContribution(region.type, "LEFT", rx2 + 1 - x1)
                )
                x1 = rx2 + 1
            if abs(rx2 - x2) < 2:
                contributions.append(
                    ChromeContribution(region.type, "RIGHT", x2 - (rx1 - 1))
                )
                x2 = rx1 - 1
        elif axis == "Y":
            if abs(ry2 - y2) < 2:
                contributions.append(
                    ChromeContribution(region.type, "TOP", y2 - (ry1 - 1))
                )
                y2 = ry1 - 1
            if abs(ry1 - y1) < 2:
                contributions.append(
                    ChromeContribution(region.type, "BOTTOM", ry2 + 1 - y1)
                )
                y1 = ry2 + 1

    return ViewportChromeInsets(
        left=max(0, x1 - win_x1),
        right=max(0, win_x2 - x2),
        top=max(0, win_y2 - y2),
        bottom=max(0, y1 - win_y1),
        contributions=tuple(contributions),
    )


def _context_window_region(area):
    """The WINDOW region hosting the ImGui canvas.

    Draw handlers and the Studio modal run with ``context.region`` set to that
    WINDOW region; prefer it so quad-view areas degrade to the active quadrant
    instead of an arbitrary one. Outside such contexts, fall back to the first
    WINDOW region of the area.
    """
    region = getattr(bpy.context, "region", None)
    if region is not None and getattr(region, "type", "") == "WINDOW":
        return region
    for region in area.regions:
        if region.type == "WINDOW":
            return region
    return None


def get_chrome_insets() -> ViewportChromeInsets:
    """Four-sided chrome insets of the current WINDOW region.

    Values are window pixels (not divided by any UI scale). All Studio
    surfaces derive edge avoidance from these insets instead of assuming
    TOOLS-left / UI-right / header-top / shelf-bottom.
    """
    area = bpy.context.area
    if area is None:
        return _ZERO_INSETS
    window_region = _context_window_region(area)
    if window_region is None:
        return _ZERO_INSETS
    cache_key = (_rna_pointer_key(area), _rna_pointer_key(window_region))
    now = time.perf_counter()
    hit = _chrome_insets_cache.get(cache_key)
    if hit is not None and now - hit[0] < _REGION_TTL:
        return hit[1]

    result = _compute_chrome_insets(area, window_region)
    _chrome_insets_cache[cache_key] = (now, result)
    return result


def _hidden_region_toggle_rect(
    region,
    widget_unit: float,
    pixelsize: float,
    area_bottom_y: float,
    area_xmax: float,
    window_ymax: float,
    *,
    modern_geometry: bool,
) -> tuple[float, float, float, float] | None:
    """Port of Blender's ``region_azone_tab_plus`` for one collapsed region.

    A hidden region keeps a zero-size ``winrct`` strip on its aligned edge;
    the expand arrow spans one ``widget_unit`` starting one unit inside the
    strip's top-most corner and bleeds half a unit *into* the viewport.
    ``region_azones_add_edge`` maps LEFT -> AE_RIGHT_TO_TOPLEFT,
    RIGHT -> AE_LEFT_TO_TOPRIGHT, TOP -> AE_BOTTOM_TO_TOPLEFT and
    BOTTOM -> AE_TOP_TO_BOTTOMRIGHT, i.e. the tab always hangs off the strip
    edge that faces the viewport interior. Returns a window-space
    ``(x1, y1, x2, y2)`` hit rect.
    """
    # Blender 5.0 enlarged these tabs from 0.7/0.4 to 1.0/0.5 widget units
    # and added a pixelsize-wide inset on the viewport-facing edge.
    tab_long = (1.0 if modern_geometry else 0.7) * widget_unit
    tab_short = (0.5 if modern_geometry else 0.4) * widget_unit
    inner_pad = pixelsize if modern_geometry else 0.0
    alignment = str(getattr(region, "alignment", "") or "").upper()
    if not alignment or alignment == "NONE":
        alignment = {"TOOLS": "LEFT", "UI": "RIGHT"}.get(region.type, "TOP")

    # Region.width/height expose ARegion.winx/winy, which Blender calculates
    # before replacing a hidden region's winrct with its collapsed edge strip.
    # Therefore they cannot recover winrct.xmax/ymax here. Side strips share
    # their long edge with the WINDOW union; headers are laid out first and
    # retain the area's full horizontal extent.
    xmin = float(region.x)
    ymin = float(region.y)
    xmax = max(xmin, area_xmax) if alignment in {"TOP", "BOTTOM"} else xmin
    ymax = max(ymin, window_ymax) if alignment in {"LEFT", "RIGHT"} else ymin

    if alignment == "LEFT":  # AE_RIGHT_TO_TOPLEFT
        return (
            xmax - inner_pad,
            ymax - 2.0 * tab_long,
            xmax + tab_short,
            ymax - tab_long,
        )
    if alignment == "RIGHT":  # AE_LEFT_TO_TOPRIGHT
        return (
            xmin - tab_short,
            ymax - 2.0 * tab_long,
            xmin + inner_pad,
            ymax - tab_long,
        )
    if alignment == "TOP":  # AE_BOTTOM_TO_TOPLEFT
        return (
            xmax - 2.0 * tab_long,
            ymin - tab_short,
            xmax - tab_long,
            ymin + inner_pad,
        )
    if alignment == "BOTTOM":  # AE_TOP_TO_BOTTOMRIGHT
        add = 1.0 if ymax == area_bottom_y else 0.0
        return (
            xmax - 2.0 * tab_long,
            ymax - (pixelsize if modern_geometry else add),
            xmax - tab_long,
            ymax - add + tab_short,
        )
    return None


def _hidden_region_toggle_entries(
    *,
    area=None,
    preferences=None,
    screen=None,
) -> tuple[
    tuple[str, tuple[float, float, float, float], bool], ...
]:
    """Region types, window-space hit rects, and user-hidden state.

    Mirrors ``region_azone_tab_plus`` plus the relevant ``region_azone_edge_poll``
    guards for the View3D TOOLS/UI/HEADER regions, so pointer events over the
    native expand arrows can pass through overlapping Studio surfaces. RNA
    exposes the collapsed strip's minimum coordinates, while its long maximum
    edge must be recovered from the Area/WINDOW bounds because ``width/height``
    are stale ``winx/winy`` values. ASSET_SHELF is intentionally excluded:
    RNA cannot distinguish a user-hidden shelf from a poll-failed one, and a
    stale hot zone would punch dead clicks through Studio surfaces into the
    scene.
    """
    if area is None:
        area = bpy.context.area
    if area is None or getattr(area, "type", "VIEW_3D") != "VIEW_3D":
        return ()

    if preferences is None:
        preferences = bpy.context.preferences
    apps = getattr(preferences, "apps", None)
    if apps is not None and not bool(
        getattr(apps, "show_regions_visibility_toggle", True)
    ):
        return ()
    if screen is None:
        try:
            screen = getattr(bpy.context, "screen", None)
        except (ReferenceError, RuntimeError):
            return ()
    try:
        screen_fullscreen = screen is not None and bool(
            getattr(screen, "show_fullscreen", False)
        )
    except (ReferenceError, RuntimeError):
        # Blender can replace/remove a Screen while the Studio modal still
        # holds the previous RNA wrapper.  A stale screen has no reliable
        # native region tabs, so skip this frame instead of breaking modal
        # event handling with a StructRNA ReferenceError.
        return ()
    if screen_fullscreen:
        return ()

    area_key = area.as_pointer()
    spaces = getattr(area, "spaces", None)
    space = getattr(spaces, "active", None)
    try:
        space_key = int(space.as_pointer()) if space is not None else 0
    except (AttributeError, ReferenceError, TypeError):
        space_key = id(space) if space is not None else 0
    visibility_state = tuple(
        bool(getattr(space, property_name, True))
        for property_name in _REGION_VISIBILITY_PROPERTIES.values()
    )
    cache_key = (area_key, space_key, *visibility_state)
    now = time.perf_counter()
    hit = _toggle_rect_cache.get(cache_key)
    if hit is not None and now - hit[0] < _REGION_TTL:
        return hit[1]

    system = preferences.system
    ui_scale = float(getattr(system, "ui_scale", 1.0) or 1.0)
    pixelsize = float(getattr(system, "pixel_size", 1.0) or 1.0)
    widget_unit = round(18.0 * ui_scale) + 2.0 * pixelsize
    app_version = tuple(getattr(getattr(bpy, "app", None), "version", (5, 0, 0)))
    modern_geometry = app_version >= (5, 0, 0)

    window_regions = [region for region in area.regions if region.type == "WINDOW"]
    if not window_regions:
        return ()
    area_xmax = float(area.x) + max(float(area.width) - 1.0, 0.0)
    top_window = max(
        window_regions,
        key=lambda region: float(region.y) + max(float(region.height) - 1.0, 0.0),
    )
    window_ymax = (
        float(top_window.y)
        + max(float(top_window.height) - 1.0, 0.0)
        - float(_compute_chrome_insets(area, top_window).top)
    )

    entries: list[tuple[str, tuple[float, float, float, float], bool]] = []
    if float(area.height) >= _HEADERY * ui_scale * 1.5:
        area_bottom_y = float(getattr(area, "y", 0.0))
        for region in area.regions:
            if region.type not in {"TOOLS", "UI", "HEADER"}:
                continue
            property_name = _REGION_VISIBILITY_PROPERTIES[region.type]
            hidden_by_user = (
                space is not None
                and hasattr(space, property_name)
                and not bool(getattr(space, property_name))
            )
            collapsed_geometry = int(region.width) <= 1 or int(region.height) <= 1
            if not hidden_by_user and not collapsed_geometry:
                continue
            rect = _hidden_region_toggle_rect(
                region,
                widget_unit,
                pixelsize,
                area_bottom_y,
                area_xmax,
                window_ymax,
                modern_geometry=modern_geometry,
            )
            if rect is not None:
                entries.append((region.type, rect, hidden_by_user))

    result = tuple(entries)
    for stale_key in tuple(_toggle_rect_cache):
        if stale_key[0] == area_key and stale_key != cache_key:
            _toggle_rect_cache.pop(stale_key, None)
    _toggle_rect_cache[cache_key] = (now, result)
    return result


def hidden_region_toggle_rects(
    *,
    area=None,
    preferences=None,
    screen=None,
) -> tuple[tuple[float, float, float, float], ...]:
    """Window-space hit rects of Blender's hidden-region expand arrows."""
    return tuple(
        rect
        for _region_type, rect, _user_hidden in _hidden_region_toggle_entries(
            area=area,
            preferences=preferences,
            screen=screen,
        )
    )


def hidden_region_toggle_at(
    x: float,
    y: float,
    *,
    area=None,
    preferences=None,
    screen=None,
    user_hidden_only: bool = False,
) -> tuple[str, tuple[float, float, float, float]] | None:
    """Return the collapsed region tab under a window-space point."""
    for region_type, rect, user_hidden in _hidden_region_toggle_entries(
        area=area,
        preferences=preferences,
        screen=screen,
    ):
        if user_hidden_only and not user_hidden:
            continue
        x1, y1, x2, y2 = rect
        if x1 <= x <= x2 and y1 <= y <= y2:
            return region_type, rect
    return None


def invalidate_hidden_region_toggle_cache(area=None) -> None:
    """Discard cached collapsed-region tabs after a visibility change."""
    if area is None:
        _toggle_rect_cache.clear()
        return
    try:
        area_key = area.as_pointer()
    except (AttributeError, ReferenceError):
        return
    for cache_key in tuple(_toggle_rect_cache):
        if cache_key[0] == area_key:
            _toggle_rect_cache.pop(cache_key, None)


def get_header_panel_height() -> int:
    return _region_size("HEADER", attr="height")


def get_tool_header_height() -> int:
    return _region_size("TOOL_HEADER", attr="height")


def get_asset_shelf_height() -> int:
    return _region_size("ASSET_SHELF", attr="height") + _region_size(
        "ASSET_SHELF_HEADER",
        attr="height",
    )


def get_footer_height() -> int:
    return _region_size("FOOTER", attr="height")


def get_top_chrome_height() -> int:
    """Top chrome inset in window pixels (legacy name; now geometric)."""
    return get_chrome_insets().top


def get_bottom_chrome_height() -> int:
    """Bottom chrome inset in window pixels (legacy name; now geometric)."""
    return get_chrome_insets().bottom
