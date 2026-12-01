"""Shared opaque settings and learning surfaces, with the settings selection rim."""
from __future__ import annotations

from slimgui import imgui

from .paint import draw_smooth_rect, draw_smooth_rect_filled


Color = tuple[float, float, float, float]
Point = tuple[float, float]
PANEL_BG: Color = (24 / 255, 24 / 255, 24 / 255, 1.0)
SURFACE_BG: Color = (38 / 255, 37 / 255, 37 / 255, 1.0)
SURFACE_EDGE: Color = (48 / 255, 48 / 255, 48 / 255, 1.0)
ACCENT: Color = (42 / 255, 130 / 255, 228 / 255, 1.0)
TEXT: Color = (229 / 255, 229 / 255, 229 / 255, 1.0)
MUTED: Color = (168 / 255, 168 / 255, 168 / 255, 1.0)
HOVER: Color = (48 / 255, 48 / 255, 48 / 255, 1.0)


def draw_settings_surface(
    dl: imgui.DrawList, lo: Point, hi: Point, *, radius: float,
    fill: Color = SURFACE_BG, edge: Color = SURFACE_EDGE,
    thickness: float = 1.0, target: str = "surfaces",
) -> None:
    """Paint a filled section; its owner handles layout and child clipping."""
    if hi[0] <= lo[0] or hi[1] <= lo[1]:
        return
    draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(fill), radius, target=target)
    if thickness > 0.0:
        # Strokes are centred on the path; inset so the parent cell/window clip keeps the whole edge.
        half = thickness * 0.5
        draw_smooth_rect(dl, (lo[0] + half, lo[1] + half), (hi[0] - half, hi[1] - half),
                         imgui.get_color_u32(edge), max(0.0, radius - half), thickness, target=target)


def draw_settings_selection_rim(
    dl: imgui.DrawList, lo: Point, hi: Point, *, radius: float,
    inset: float = 2.0, thickness: float = 1.0, inner_radius: float | None = None,
) -> None:
    """Paint the settings selection's inset highlight over an opaque plate."""
    if hi[0] - lo[0] <= inset * 2 or hi[1] - lo[1] <= inset * 2:
        return
    draw_smooth_rect(
        dl, (lo[0] + inset, lo[1] + inset), (hi[0] - inset, hi[1] - inset),
        imgui.get_color_u32((1.0, 1.0, 1.0, 0.2)),
        max(0.0, radius - inset) if inner_radius is None else inner_radius,
        thickness, target="controls",
    )


def draw_settings_selection(
    dl: imgui.DrawList, lo: Point, hi: Point, *, selected: bool,
    hovered: bool = False, radius: float = 8.0, inset: float = 2.0,
    inner_radius: float = 6.0, thickness: float = 1.0,
    background: Color = SURFACE_BG, accent: Color = ACCENT,
    hover: Color = HOVER,
) -> None:
    """Use the full settings accent fill and one translucent inner outline."""
    fill = accent if selected else hover if hovered else background
    draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(fill), radius, target="controls")
    if selected:
        draw_settings_selection_rim(dl, lo, hi, radius=radius, inset=inset,
                                    inner_radius=inner_radius, thickness=thickness)
