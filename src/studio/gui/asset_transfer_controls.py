"""Typed compact transfer card shared by asset imports and the gallery."""
from __future__ import annotations

from dataclasses import dataclass
from slimgui import imgui
from .asset_browser_chrome import draw_browser_button
from .app.themes import get_theme
from .app.themes.asset_browser import asset_browser_colors
from .paint import draw_ellipsized_text, draw_centered_icon
from .settings_surfaces import draw_settings_selection
from .material_symbols import material_icon
from .widgets import CustomWidgets
from ...i18n import _T


@dataclass(frozen=True)
class TransferCard:
    title: str
    detail: str = ""
    fraction: float = 0.0
    status: str = ""
    cancelable: bool = True


def draw_transfer_card(ident: str, card: TransferCard, width: float, *, unit: float) -> str:
    colors = asset_browser_colors()
    start = imgui.get_cursor_screen_pos()
    draw = imgui.get_window_draw_list()
    draw_ellipsized_text(draw, start, (start[0]+width-38*unit,start[1]+26*unit), card.title, colors["text"])
    imgui.set_cursor_screen_pos((start[0]+width-28*unit,start[1]))
    action = "collapse" if draw_browser_button(ident+":collapse", "−", 28*unit, unit=unit) else ""
    imgui.set_cursor_screen_pos((start[0],start[1]+33*unit))
    imgui.text_wrapped(card.detail)
    lo = imgui.get_cursor_screen_pos()
    draw.add_rect_filled(lo, (lo[0]+width,lo[1]+5*unit), imgui.get_color_u32(colors["track"]), 2*unit)
    draw.add_rect_filled(lo, (lo[0]+width*min(1,max(0,card.fraction)),lo[1]+5*unit),
                         imgui.get_color_u32(colors["import_action"]), 2*unit)
    imgui.dummy((width,12*unit))
    imgui.text_wrapped(card.status)
    if card.cancelable and draw_browser_button(ident+":cancel", _T("Cancel import"), width, unit=unit):
        action = "cancel"
    return action


def draw_storage_modes(ident: str, selected: str, width: float, *, unit: float,
                       rects: dict[str, tuple[float,float,float,float]]) -> str:
    """Two 82-unit choice tiles; stack below 350 units without shrinking labels."""
    colors = asset_browser_colors()
    origin = imgui.get_cursor_screen_pos()
    stacked = width < 350*unit
    tile_width = width if stacked else (width-10*unit)/2
    for index,(mode,label,detail,icon) in enumerate((
            ("managed","Copy to library","Independent library copy","copy"),
            ("external","Reference original files","Keep original location","link"))):
        lo = (origin[0]+(0 if stacked else index*(tile_width+10*unit)),
              origin[1]+(index*92*unit if stacked else 0))
        imgui.set_cursor_screen_pos(lo)
        if CustomWidgets.invisible_button(ident+":"+mode,(tile_width,82*unit),flags=imgui.ButtonFlags.ENABLE_NAV):
            selected = mode
        rects["import:mode:"+mode] = (*lo,tile_width,82*unit)
        draw = imgui.get_window_draw_list()
        hi = (lo[0]+tile_width,lo[1]+82*unit)
        active = mode == selected
        neon_selected = active and get_theme().name == "neon"
        if neon_selected:
            fill = (colors["primary_pressed"] if imgui.is_item_active() else
                    colors["primary_hover"] if imgui.is_item_hovered() else colors["primary"])
            draw_settings_selection(draw, lo, hi, selected=True, radius=6*unit,
                                    inset=2*unit, inner_radius=4*unit, thickness=unit, accent=fill)
        else:
            draw.add_rect_filled(lo,hi,imgui.get_color_u32(colors["hover"] if imgui.is_item_hovered() else colors["bg"]),6*unit)
            draw.add_rect(lo,hi,imgui.get_color_u32(colors["accent"] if active else colors["line"]),6*unit,thickness=1.5*unit)
        draw_centered_icon(draw,(lo[0]+12*unit,lo[1]+10*unit),(lo[0]+34*unit,lo[1]+32*unit),
                           material_icon(icon),(21*unit,21*unit),colors["on_primary"] if neon_selected else colors["accent"] if active else colors["text"])
        if active:
            draw.add_text((hi[0]-24*unit,lo[1]+10*unit),imgui.get_color_u32(colors["on_primary"] if neon_selected else colors["accent"]),"✓")
        draw_ellipsized_text(draw,(lo[0]+12*unit,lo[1]+36*unit),(hi[0]-8*unit,lo[1]+56*unit),_T(label),colors["on_primary"] if neon_selected else colors["text"])
        draw_ellipsized_text(draw,(lo[0]+12*unit,lo[1]+58*unit),(hi[0]-8*unit,hi[1]-5*unit),_T(detail),colors["on_primary"] if neon_selected else colors["muted"])
    imgui.set_cursor_screen_pos((origin[0],origin[1]+(184 if stacked else 92)*unit))
    return selected
