"""Where a tab sits in the Properties editor's navigation bar (Blender 5.x).

Measured natively at resolution scale 1.0 with a mesh, a camera, a light, an
empty and no active object (``docs/design/references/agent-guide``): tab
centres are 21.5 px below the bar's top and 28 px apart, and Blender adds an
8 px separator after every group that shows a tab. The bar's
``tab_search_results`` holds one entry per tab and separator, so its length
confirms this model before anything is drawn; any other layout (a future
Blender, a scrolled bar) gets no tab rectangle and the caller frames the bar.
"""
from __future__ import annotations


Rect = tuple[float, float, float, float]

# SpaceProperties.context identifiers in navigation order, grouped as Blender separates them.
GROUPS: tuple[tuple[str, ...], ...] = (
    ("TOOL",),
    ("RENDER", "OUTPUT", "VIEW_LAYER", "SCENE", "WORLD"),
    ("COLLECTION",),
    ("OBJECT", "MODIFIER", "SHADERFX", "PARTICLES", "PHYSICS", "CONSTRAINT", "DATA", "BONE", "BONE_CONSTRAINT",
     "MATERIAL"),
    ("TEXTURE",),
    ("STRIP", "STRIP_MODIFIER"),
)
TABS: tuple[str, ...] = tuple(tab for group in GROUPS for tab in group)
FIRST_CENTRE = 21.5
PITCH = 28.
GROUP_GAP = 8.
TAB_SIZE = 26.
TAB_INSET = 3.


def tab_centres(tabs: tuple[str, ...]) -> tuple[dict[str, float], int]:
    """Each shown tab's centre below the bar's top at scale 1, and how many separators Blender adds."""
    shown = set(tabs)
    centres: dict[str, float] = {}
    offset = FIRST_CENTRE
    separators = 0
    for group in GROUPS:
        present = [tab for tab in group if tab in shown]
        for tab in present:
            centres[tab] = offset
            offset += PITCH
        if present:
            separators += 1
            offset += GROUP_GAP
    return centres, separators


def tab_rect(tabs: tuple[str, ...], target: str, *, entries: int, bar: Rect, scale: float) -> Rect | None:
    """The target tab in ``bar``'s coordinates (top-left origin), or ``None`` when the model does not hold."""
    if scale <= 0. or target not in tabs or any(tab not in TABS for tab in tabs):
        return None
    centres, separators = tab_centres(tabs)
    if len(tabs) + separators != entries:
        return None
    x, y, width, height = bar
    centre = y + centres[target] * scale
    half = TAB_SIZE * .5 * scale
    if centre + half > y + height or width <= TAB_INSET * scale:
        return None
    return x + TAB_INSET * scale, centre - half, width - TAB_INSET * scale, TAB_SIZE * scale


__all__ = ["GROUPS", "TABS", "tab_centres", "tab_rect"]
