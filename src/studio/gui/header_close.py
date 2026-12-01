"""Shared circular close control for Studio panel headers."""

from __future__ import annotations

from slimgui import imgui

from .app.themes import Theme, get_theme
from .app.themes.scheme import Color
from .paint import StrokeLayer, draw_gradient_circle_surface, stroke_layers
from .texture import TexturePool
from .widgets import CustomWidgets


HEADER_CLOSE_ICON = "common/chrome/panel_close"
# Plain X glyph for editors whose close dismisses a document rather than a panel.
HEADER_CLOSE_DISMISS_ICON = "material_symbols/close"

_cached_theme: Theme | None = None
_cached_gradients: tuple[tuple[Color, Color], ...] = ()
_cached_strokes: tuple[StrokeLayer, ...] = ()
_cached_tints: tuple[Color | None, ...] = ()


def _close_style(
    theme: Theme,
) -> tuple[tuple[tuple[Color, Color], ...], tuple[StrokeLayer, ...], tuple[Color | None, ...]]:
    """Resolve fixed colors once for the current immutable theme instance."""
    global _cached_theme, _cached_gradients, _cached_strokes, _cached_tints
    if _cached_theme is not theme:
        skin = theme.skins.header_close
        if skin is None:
            base = theme.palette.danger
            hovered = (
                min(base[0] + 0.08, 1.0),
                min(base[1] + 0.08, 1.0),
                min(base[2] + 0.08, 1.0),
                base[3],
            )
            active = (base[0] * 0.85, base[1] * 0.85, base[2] * 0.85, base[3])
            fills = (base, hovered, active)
            # The glyph texture is already white on the danger plate.
            _cached_tints = (None, None, None)
        else:
            fills = (skin.fill.normal, skin.fill.hovered, skin.fill.pressed)
            _cached_tints = (skin.label.normal, skin.label.hovered, skin.label.pressed)
        _cached_gradients = tuple(
            ((fill[0] * 0.82, fill[1] * 0.82, fill[2] * 0.82, fill[3]), fill)
            for fill in fills
        )
        _cached_strokes = stroke_layers(theme.controls.window.stroke)
        _cached_theme = theme
    return _cached_gradients, _cached_strokes, _cached_tints


def draw_header_close_button(
    button_id: str,
    diameter: float,
    *,
    theme: Theme | None = None,
    icon: str = HEADER_CLOSE_ICON,
) -> bool:
    """Draw the close circle (danger gradient unless the theme skins it) and return its interaction."""
    gradients, strokes, tints = _close_style(theme if theme is not None else get_theme())
    pos = imgui.get_cursor_screen_pos()
    clicked = CustomWidgets.invisible_button(button_id, (diameter, diameter), sound_key="close")
    state = 2 if imgui.is_item_active() else 1 if imgui.is_item_hovered() else 0
    fill_left, fill_right = gradients[state]
    draw_list = imgui.get_window_draw_list()
    draw_gradient_circle_surface(
        draw_list,
        pos,
        (pos[0] + diameter, pos[1] + diameter),
        fill_left,
        fill_right,
        strokes,
    )

    visual_min = (float(round(pos[0])), float(round(pos[1])))
    visual_diameter = max(1.0, float(round(diameter)))
    icon_size = max(1.0, float(round(visual_diameter * 0.5)))
    icon_x = float(round(visual_min[0] + (visual_diameter - icon_size) * 0.5))
    icon_y = float(round(visual_min[1] + (visual_diameter - icon_size) * 0.5))
    tint = tints[state]
    if tint is None:
        draw_list.add_image(
            TexturePool.get_tex_id(icon),
            (icon_x, icon_y),
            (icon_x + icon_size, icon_y + icon_size),
        )
    else:
        draw_list.add_image(
            TexturePool.get_tex_id(icon),
            (icon_x, icon_y),
            (icon_x + icon_size, icon_y + icon_size),
            col=imgui.get_color_u32(tint),
        )
    return clicked
