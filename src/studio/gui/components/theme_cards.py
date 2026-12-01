"""Compact theme cards and production rows shared by Studio and its gallery."""
from __future__ import annotations
from dataclasses import dataclass
from slimgui import imgui
from ..app.themes.asset_browser import asset_browser_colors
from ..paint import draw_ellipsized_text, draw_centered_icon
from ..texture import TexturePool
from ..widgets import CustomWidgets
from ..material_symbols import material_icon


@dataclass(frozen=True)
class ThemeProductionRow:
    id: str
    name: str
    route: str
    status: str
    sample: bool = False


def draw_theme_row(row: ThemeProductionRow, width: float, *, unit: float, selected: bool = False, interactive: bool = True) -> bool:
    colors = asset_browser_colors()
    if interactive:
        clicked = CustomWidgets.invisible_button('##theme-slot:' + row.id, (width, 53 * unit), flags=imgui.ButtonFlags.ENABLE_NAV)
    else:
        imgui.dummy((width, 53 * unit))
        clicked = False
    lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
    draw = imgui.get_window_draw_list()
    if selected or (interactive and imgui.is_item_hovered()):
        draw.add_rect_filled(lo, hi, imgui.get_color_u32(colors['selected'] if selected else colors['hover']), 5*unit)
    draw_centered_icon(draw, lo, (lo[0]+30*unit,hi[1]), material_icon('model'), (18*unit,18*unit), colors['accent'] if row.sample else colors['muted'])
    draw_ellipsized_text(draw, (lo[0]+34*unit,lo[1]+3*unit), (hi[0]-10*unit,lo[1]+29*unit), row.name, colors['text'])
    draw_ellipsized_text(draw, (lo[0]+34*unit,lo[1]+28*unit), (hi[0]-10*unit,hi[1]), row.route+' · '+row.status, colors['muted'])
    return clicked


@dataclass(frozen=True)
class ThemeCover:
    id: str
    name: str
    status: str
    image: str = ''
    compact: bool = False


def draw_theme_cover(card: ThemeCover, width: float, *, unit: float) -> bool:
    colors = asset_browser_colors()
    clicked = CustomWidgets.invisible_button('##theme-cover:' + card.id, (width, (90 if card.compact else 162)*unit), flags=imgui.ButtonFlags.ENABLE_NAV)
    lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
    draw = imgui.get_window_draw_list()
    draw.add_rect_filled(lo, hi, imgui.get_color_u32(colors['hover'] if imgui.is_item_hovered() else colors['sidebar']), 6*unit)
    art_hi = hi[0], hi[1]-46*unit
    texture = TexturePool.get_preview_tex_id(card.image) if card.image else 0
    tex = TexturePool.get_tex(texture) if texture else None
    if tex is not None and not TexturePool.is_placeholder_tex_id(texture):
        CustomWidgets.draw_fitted_image(draw, texture, lo, art_hi, tex.width/max(tex.width,tex.height), tex.height/max(tex.width,tex.height), 6*unit, mode='FIT')
    else:
        draw_centered_icon(draw, lo, art_hi, material_icon('groups'), ((24 if card.compact else 44)*unit,)*2, colors['muted'])
    draw_ellipsized_text(draw, (lo[0]+10*unit,art_hi[1]+3*unit), (hi[0]-10*unit,hi[1]-19*unit), card.name, colors['text'])
    draw_ellipsized_text(draw, (lo[0]+10*unit,hi[1]-21*unit), (hi[0]-10*unit,hi[1]-2*unit), card.status, colors['muted'])
    return clicked
