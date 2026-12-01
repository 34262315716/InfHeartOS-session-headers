"""Where a demo's hand goes outside Studio's viewport: the Properties editor's tabs and buttons, and an
editor borrowed as Properties while the layout has none.

Blender does not tell Python where its buttons are, so this module works them out:
- **Tabs.** The navigation bar follows ``gui/properties_tabs.py``.
- **Buttons.** The buttons a demo clicks sit at fixed places in the main region's content. These
  were measured natively on Blender 5.2 at interface scale 1:
  - the material tab's New button;
  - its Base Color field, with the Preview panel folded as Blender starts it;
  - the modifier tab's Add Modifier button;
  - the first row of a tab, which is where Blender's property search leaves a lone property.
  ``View2D.view_to_region`` turns these into the region's pixels, scrolling and zoom included. A
  spot below the region shows after a few wheel notches; each ``view2d.scroll_down`` moves the
  content 40 region pixels.
- **Editor type.** The editor-type button is at the start of an area's header.

Points are window pixels with a top-left origin. Reading never changes anything. The changes (switch
an area, open a tab, light a property with the search, scroll) run on the host timer, and each
returns what it replaced so the demo can put it back.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil

import bpy

from ..gui.properties_tabs import TAB_INSET, TAB_SIZE, tab_centres, tab_rect
from ...logger import logger
from .editor_reveal import shown_tabs

Rect = tuple[float, float, float, float]
Point = tuple[float, float]

# Content spots per tab, in view pixels at scale 1: (x from the left, y below the top of the content).
SPOTS: dict[tuple[str, str], tuple[float, float]] = {
    ("MATERIAL", "new"): (141., 138.),
    ("MATERIAL", "base_color"): (154., 264.),
    ("MODIFIER", "add"): (116., 53.),
}
FIRST_ROW = (162., 53.)
# The editor-type button, from the header's top-left at scale 1.
TYPE_BUTTON = (22., 13.)
# A wheel notch scrolls the Properties editor this far (region pixels), and a spot is clicked only this
# far inside the region (clear of the frame's label at the bottom).
NOTCH = 40.
_MARGIN = 48.
_ERRORS = (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError)
# Editors worth borrowing as Properties, best first; any other editor that is tall enough comes after.
_BORROW = ("OUTLINER", "TIMELINE", "DOPESHEET", "INFO", "CONSOLE", "TEXT_EDITOR", "FILES", "ASSETS", "SPREADSHEET")
_BORROW_HEIGHT = 120


@dataclass(frozen=True)
class Spot:
    """A place in an editor: where it will be (window pixels) once the wheel turned ``notches`` (down,
    positive) to show it, and where it is now (``here``). Both are kept inside the region: a place the
    wheel cannot bring in is pointed at from the region's edge."""

    point: Point
    notches: int = 0
    here: Point | None = None


def ui_scale() -> float:
    return float(bpy.context.preferences.system.ui_scale)


def window_rect(region: bpy.types.Region | bpy.types.Area, window: bpy.types.Window) -> Rect:
    """A region or area in window pixels with a top-left origin."""
    return float(region.x), float(window.height - region.y - region.height), float(region.width), float(region.height)


def region(area: bpy.types.Area, kind: str = "WINDOW") -> bpy.types.Region | None:
    return next((item for item in area.regions if item.type == kind and item.width > 1 and item.height > 1), None)


def properties_area(window: bpy.types.Window, host: bpy.types.Area) -> bpy.types.Area | None:
    try:
        return next((area for area in window.screen.areas if area.type == "PROPERTIES" and area != host), None)
    except _ERRORS:
        return None


def borrow_area(window: bpy.types.Window, host: bpy.types.Area) -> bpy.types.Area | None:
    """The editor a demo switches to Properties for a while: the Outliner first, never a 3D View."""
    try:
        areas = [area for area in window.screen.areas
                 if area != host and area.type != "VIEW_3D" and area.height >= _BORROW_HEIGHT * ui_scale()]
    except _ERRORS:
        return None

    def rank(area: bpy.types.Area) -> tuple[int, int]:
        kind = area.ui_type
        return (_BORROW.index(kind) if kind in _BORROW else len(_BORROW), -area.height)

    return min(areas, key=rank, default=None)


def type_button(area: bpy.types.Area, window: bpy.types.Window) -> Point | None:
    """The editor-type button at the start of the area's header."""
    header = region(area, "HEADER")
    if header is None:
        return None
    x, y, _width, _height = window_rect(header, window)
    scale = ui_scale()
    return x + TYPE_BUTTON[0] * scale, y + TYPE_BUTTON[1] * scale


def tab_rect_in(area: bpy.types.Area, window: bpy.types.Window, tab: str) -> Rect | None:
    """``tab`` in the Properties navigation bar; the whole bar when its layout is not the known one."""
    try:
        space = area.spaces.active
        bar = region(area, "NAVIGATION_BAR")
        if bar is None or area.type != "PROPERTIES":
            return None
        whole = window_rect(bar, window)
        found = tab_rect(shown_tabs(space), tab, entries=len(space.tab_search_results), bar=whole, scale=ui_scale())
    except _ERRORS:
        return None
    return found if found is not None else whole


def tab_spot(area: bpy.types.Area, window: bpy.types.Window, tab: str) -> tuple[Spot, Rect] | None:
    """``tab`` in the Properties navigation bar: its middle with the wheel notches that bring it into a short
    bar, and its rectangle once there. ``None`` when the bar does not hold the known layout."""
    try:
        space = area.spaces.active
        bar = region(area, "NAVIGATION_BAR")
        if bar is None or area.type != "PROPERTIES":
            return None
        tabs = shown_tabs(space)
        if tab not in tabs:
            return None
        centres, separators = tab_centres(tabs)
        if len(tabs) + separators != len(space.tab_search_results):
            return None
        scale = ui_scale()
        found = bar.view2d.view_to_region(bar.width * .5, -centres[tab] * scale, clip=False)
    except _ERRORS:
        return None
    bottom = float(found[1])
    notches, _margin = _notches(bottom, bar.height, _MARGIN * scale)
    bottom += notches * NOTCH
    x, y = bar.x + bar.width * .5, window.height - bar.y - bottom
    half = TAB_SIZE * .5 * scale
    inset = TAB_INSET * scale
    return Spot((x, y), notches), (float(bar.x) + inset, y - half, bar.width - inset, half * 2.)


def _notches(bottom: float, height: float, margin: float) -> tuple[int, float]:
    """The wheel notches (down, positive) that bring a point ``bottom`` above a region's bottom into it."""
    if bottom < margin:
        return ceil((margin - bottom) / NOTCH), margin
    if bottom > height - margin:
        return -ceil((bottom - height + margin) / NOTCH), margin
    return 0, margin


def tab_point(area: bpy.types.Area, window: bpy.types.Window, tab: str) -> Point | None:
    """The middle of ``tab`` in the Properties navigation bar (near the bar's top when the layout is unknown)."""
    found = tab_rect_in(area, window, tab)
    if found is None:
        return None
    middle = found[1] + found[3] * .5
    if found[3] > 60. * ui_scale():
        middle = found[1] + 22. * ui_scale()
    return found[0] + found[2] * .5, middle


def content_spot(area: bpy.types.Area, window: bpy.types.Window, tab: str, name: str) -> Spot | None:
    """Where ``name`` of ``tab`` is in the main region now, and the notches it takes to bring it in.

    Blender stops scrolling at the end of the content, so a caller turns the wheel first and then reads
    the place again."""
    main = region(area)
    if main is None:
        return None
    scale = ui_scale()
    x, y = SPOTS.get((tab, name), FIRST_ROW)
    try:
        found = main.view2d.view_to_region(x * scale, -y * scale, clip=False)
    except _ERRORS:
        return None
    left, bottom = float(found[0]), float(found[1])
    margin = _MARGIN * scale
    notches, _margin = _notches(bottom, main.height, margin)

    def inside(height: float) -> float:
        return window.height - main.y - min(max(height, margin * .5), main.height - margin * .5)

    return Spot((main.x + left, inside(bottom + notches * NOTCH)), notches, (main.x + left, inside(bottom)))


def scroll(area: bpy.types.Area, window: bpy.types.Window, notches: int, kind: str = "WINDOW") -> None:
    """Turn the wheel over a region of the area (the main one, or the navigation bar): down for positive notches."""
    main = region(area, kind)
    if main is None or not notches:
        return
    try:
        with bpy.context.temp_override(window=window, area=area, region=main):
            for _notch in range(abs(notches)):
                (bpy.ops.view2d.scroll_down if notches > 0 else bpy.ops.view2d.scroll_up)()
        area.tag_redraw()
    except _ERRORS:
        logger.debug("The demo could not scroll the %s editor", area.type if area else "")


def switch(area: bpy.types.Area, ui_type: str) -> str:
    """Show ``ui_type`` in the area; returns what it showed ("" when it could not switch)."""
    try:
        previous = area.ui_type
        if previous != ui_type:
            area.ui_type = ui_type
            area.tag_redraw()
        return previous
    except _ERRORS:
        logger.debug("The demo could not switch an area to %s", ui_type)
        return ""


def open_tab(area: bpy.types.Area, tab: str) -> str:
    """Open a Properties tab; returns the tab it shows now ("" when the object offers no such tab)."""
    try:
        space = area.spaces.active
        space.context = tab
        area.tag_redraw()
        return space.context
    except _ERRORS:
        logger.debug("The demo could not open the %s tab", tab)
        return ""


def light(area: bpy.types.Area, text: str) -> str | None:
    """Light ``text`` with Blender's property search; returns the search it replaced (``None``: nothing set)."""
    try:
        space = area.spaces.active
        previous = space.search_filter
        if previous != text:
            space.search_filter = text
            area.tag_redraw()
        return previous
    except _ERRORS:
        return None


__all__ = ["FIRST_ROW", "NOTCH", "SPOTS", "Spot", "TYPE_BUTTON", "borrow_area", "content_spot", "light", "open_tab",
           "properties_area", "region", "scroll", "switch", "tab_point", "tab_rect_in", "tab_spot", "type_button",
           "ui_scale", "window_rect"]
