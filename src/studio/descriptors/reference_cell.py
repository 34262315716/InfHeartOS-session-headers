"""The generators' reference cell look, shared by every reference grid.

Descriptors keep their own labels, drag sources and actions; these helpers
own the geometry and paint: the thumbnail/add ImageCell configuration, the
transparent close hit area at the cell's top-right and its hover icon.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from slimgui import imgui

from .asset_list import (
    VIRTUAL_ASSET_ICON_OFFSET_Y,
    add_icon_offset_y,
    asset_cell_rounding,
    asset_label_rounding,
    reference_bar_colors,
)
from ..gui.app.style_scopes import push_cell_button_transparent
from ..gui.app.themes import Theme
from ..gui.controls import ImageCell, ImageCellResult, Vec2
from ..gui.texture import TexturePool
from ..gui.widgets import CustomWidgets

if TYPE_CHECKING:
    from ..studio import AIStudio

REFERENCE_CLOSE_SIZE = 30.0


@dataclass(frozen=True, slots=True)
class ReferenceCloseButton:
    """The close hit area of one reference cell; ``pmin`` is ``None`` while it is hidden."""

    clicked: bool = False
    pmin: Vec2 | None = None
    pmax: Vec2 | None = None
    hovered: bool = False
    active: bool = False


def texture_fit(icon: int) -> Vec2:
    """The texture's aspect normalized to its longer side; square while it is not loaded."""
    texture = TexturePool.get_tex(icon)
    if texture is None:
        return (1.0, 1.0)
    longest = max(texture.width, texture.height, 1)
    return (texture.width / longest, texture.height / longest)


def render_reference_add_cell(app: "AIStudio", cell: ImageCell, size: float, label: str,
                              theme: Theme, *, icon_name: str = "media/source_add",
                              height: float | None = None) -> ImageCellResult:
    """The "add a reference" cell, centered when its caption is hidden.

    ``icon_name`` swaps source_add for a placeholder drawn on the same 512px
    canvas with the same visible center, such as a multi-view direction icon.
    ``height`` makes it a ``size``-wide rectangle that keeps the square cell's rounding and icon.
    """
    icon = TexturePool.get_tex_id(icon_name)
    fill, ink = reference_bar_colors(theme, add=True)
    short = size if height is None else min(size, height)
    imgui.set_next_item_allow_overlap()
    cell.size(size, size if height is None else height).bar(
        label,
        imgui.get_color_u32(fill),
        ink,
    ).image_rounding(asset_cell_rounding(short, theme)).bar_rounding(
        asset_label_rounding(short, theme)
    ).tex_aspect(*texture_fit(icon)).image_offset_y(
        add_icon_offset_y(label, short)
    ).show_border(True)
    return cell.render(app, icon)


def render_reference_image_cell(app: "AIStudio", cell: ImageCell, icon: int, size: float, label: str,
                                theme: Theme, *, fit_mode: str, virtual: bool = False,
                                height: float | None = None) -> ImageCellResult:
    """One reference thumbnail; ``virtual`` lifts render-source icons like the generators do.

    ``height`` makes it a ``size``-wide rectangle that keeps the square cell's rounding.
    """
    fill, ink = reference_bar_colors(theme)
    width, size = size, (size if height is None else min(size, height))
    imgui.set_next_item_allow_overlap()
    cell.size(width, width if height is None else height).bar(
        label,
        imgui.get_color_u32(fill),
        ink,
    ).image_rounding(asset_cell_rounding(size, theme)).bar_rounding(
        asset_label_rounding(size, theme)
    ).tex_aspect(*texture_fit(icon)).fit_mode(fit_mode).image_inset(
        0.0
    ).image_offset_y(
        VIRTUAL_ASSET_ICON_OFFSET_Y if virtual else 0.0
    ).show_border(True)
    return cell.render(app, icon)


def reference_close_button(widget_id: str, *, enabled: bool,
                           size: float = REFERENCE_CLOSE_SIZE) -> ReferenceCloseButton:
    """The transparent close hit area over the top-right of the cell just rendered.

    Call it right after the cell, inside zero item spacing. ``enabled=False``
    (a drag in flight) skips the button so the cell stays a clean drop target.
    """
    imgui.same_line()
    pos = imgui.get_cursor_pos()
    imgui.set_cursor_pos((pos[0] - size, pos[1]))
    if not enabled:
        return ReferenceCloseButton()
    scope = push_cell_button_transparent()
    try:
        clicked = CustomWidgets.button(widget_id, (size, size))
        return ReferenceCloseButton(
            clicked=clicked,
            pmin=imgui.get_item_rect_min(),
            pmax=imgui.get_item_rect_max(),
            hovered=imgui.is_item_hovered(),
            active=imgui.is_item_active(),
        )
    finally:
        scope.pop()


def draw_reference_close_icon(button: ReferenceCloseButton, theme: Theme) -> None:
    """Paint the accent close glyph over a visible close hit area."""
    if button.pmin is None or button.pmax is None:
        return
    color = theme.palette.accent
    if button.active:
        color = theme.palette.accent_active
    elif button.hovered:
        color = theme.palette.accent_hovered
    imgui.get_window_draw_list().add_image(
        TexturePool.get_tex_id("common/chrome/close"), button.pmin, button.pmax,
        col=imgui.get_color_u32(color),
    )
