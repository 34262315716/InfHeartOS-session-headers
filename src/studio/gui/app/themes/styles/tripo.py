"""Tripo brand colors on the shared Neon geometry.

Colors carry roles, as in Tripo Studio: yellow marks the current location and
the one main action, an inverted plate marks the chosen segment, indigo marks
focus, on-states, guidance and selected content, and teal, amber and red only
report state. Every label/fill pair keeps a 4.5:1 contrast ratio.
"""
from __future__ import annotations

from dataclasses import replace

from ..base import (
    AssetTypeColors,
    ButtonTheme,
    CheckboxColors,
    ControlColors,
    ControlTheme,
    DropdownColors,
    EnumTileColors,
    HistorySkin,
    NavigationSkin,
    Palette,
    ProgressColors,
    SegmentSkin,
    SliderColors,
    Stroke,
    StudioSkins,
    TextInputColors,
    WindowColors,
    state,
)
from ..const import _BLACK, _TRANSPARENT, _WHITE, _rgb
from .neon import NEON_THEME

# Neutral ladder: panel plate, inset plate, cards and rows, then controls.
_BG = _rgb(24, 24, 27)
_RAISED = _rgb(31, 31, 35)
_SURFACE = _rgb(35, 35, 39)
_SURFACE_HOVERED = _rgb(46, 46, 52)
_BUTTON = _rgb(42, 42, 48)
_BUTTON_HOVERED = _rgb(52, 52, 59)
_BUTTON_PRESSED = _rgb(36, 36, 41)
_BORDER = _rgb(58, 58, 66)
_DIVIDER = _rgb(46, 46, 52)
_TEXT = _rgb(244, 244, 246)
_TEXT_MUTED = _rgb(156, 156, 166)
_TEXT_DISABLED = _rgb(110, 110, 120)
_ICON_INACTIVE = _rgb(201, 201, 208)

# Brand yellow: location and the one main action, always with dark ink.
_YELLOW = _rgb(255, 212, 59)
_YELLOW_HOVERED = _rgb(255, 223, 102)
_YELLOW_PRESSED = _rgb(232, 189, 38)
_INK = _rgb(18, 18, 20)

# Indigo: focus, on-states, guidance and selected content. Fills carry white
# labels; the palette accent is drawn as text and glyphs on the dark plates.
_INDIGO = _rgb(91, 75, 240)
_INDIGO_HOVERED = _rgb(106, 91, 247)
_INDIGO_PRESSED = _rgb(79, 63, 230)
_INDIGO_ACCENT = _rgb(122, 108, 255)
_INDIGO_TEXT = _rgb(143, 132, 255)

# Inverted plate for the chosen option of a segmented control or tab.
_INVERTED = _rgb(242, 242, 244)
_INVERTED_PRESSED = _rgb(222, 222, 226)

_TEAL = _rgb(46, 196, 160)
_AMBER = _rgb(245, 165, 36)
_RED = _rgb(255, 77, 79)
_CLOSE_HOVERED = _rgb(204, 46, 60)
_CLOSE_PRESSED = _rgb(188, 40, 54)

_RAIL_SELECTED = _rgb(50, 50, 57)
_RAIL_SELECTED_HOVERED = _rgb(58, 58, 66)
_RAIL_SELECTED_PRESSED = _rgb(44, 44, 50)

# Workspace identities keep Neon's hue families, deep enough for white glyphs.
_NAV_IMAGE = _rgb(22, 122, 95)
_NAV_VIDEO = _rgb(196, 45, 92)
_NAV_MODEL = _rgb(150, 98, 16)
_NAV_CUSTOMER = _rgb(52, 96, 214)

_NEUTRAL_LABEL = state(_TEXT, _TEXT, _TEXT, _TEXT_DISABLED)
_ON_INDIGO = state(_WHITE, _WHITE, _WHITE, _TEXT_DISABLED)
_INDIGO_BUTTON = ControlColors(
    fill=state(_INDIGO, _INDIGO_HOVERED, _INDIGO_PRESSED, _SURFACE),
    label=_ON_INDIGO,
)
_INVERTED_BUTTON = ControlColors(
    fill=state(_INVERTED, _WHITE, _INVERTED_PRESSED, _SURFACE),
    label=state(_INK, _INK, _INK, _TEXT_DISABLED),
)


def _identity(color: tuple[float, float, float, float]) -> ControlColors:
    return ControlColors(fill=state(color), label=state(_WHITE))


TRIPO_THEME = replace(
    NEON_THEME,
    name="tripo",
    display_name="Tripo",
    palette=Palette(
        bg_base=_BG,
        surface=_SURFACE,
        surface_raised=_RAISED,
        surface_hovered=_SURFACE_HOVERED,
        text=_TEXT,
        text_muted=_TEXT_MUTED,
        text_disabled=_TEXT_DISABLED,
        accent=_INDIGO_ACCENT,
        accent_hovered=_INDIGO_TEXT,
        accent_active=_INDIGO,
        danger=_RED,
        warning=_AMBER,
        success=_TEAL,
        border=_BORDER,
        divider=_DIVIDER,
        overlay_bar_bg=_RAISED,
        input_area_bg=_SURFACE,
        icon_inactive=_ICON_INACTIVE,
    ),
    controls=ControlTheme(
        buttons=ButtonTheme(
            default=ControlColors(
                fill=state(_BUTTON, _BUTTON_HOVERED, _BUTTON_PRESSED, _SURFACE),
                label=_NEUTRAL_LABEL,
            ),
            primary=ControlColors(
                fill=state(_YELLOW, _YELLOW_HOVERED, _YELLOW_PRESSED, _BUTTON),
                label=state(_INK, _INK, _INK, _TEXT_DISABLED),
            ),
            secondary=ControlColors(
                fill=state(_SURFACE, _SURFACE_HOVERED, _BUTTON_PRESSED, _SURFACE),
                label=_NEUTRAL_LABEL,
            ),
            ghost=ControlColors(fill=state(_TRANSPARENT), label=_NEUTRAL_LABEL),
            selected=_INDIGO_BUTTON,
            close=ControlColors(
                fill=state(_BUTTON, _CLOSE_HOVERED, _CLOSE_PRESSED, _SURFACE),
                label=state(_WHITE, _WHITE, _WHITE, _TEXT_DISABLED),
            ),
            help=ControlColors(
                fill=state(_SURFACE, _SURFACE_HOVERED, _BUTTON_PRESSED, _SURFACE),
                label=_NEUTRAL_LABEL,
            ),
        ),
        slider=SliderColors(
            track=state(_TRANSPARENT, _SURFACE, (*_INDIGO[:3], 0.2)),
            grab=state(_INDIGO, _INDIGO_HOVERED, _INDIGO_PRESSED),
            label=state((*_TEXT[:3], 0.8), _TEXT, _TEXT),
        ),
        dropdown=DropdownColors(
            box=ControlColors(
                fill=state(_RAISED, _BUTTON_HOVERED, _BUTTON_PRESSED, _SURFACE),
                label=_NEUTRAL_LABEL,
            ),
            popup_bg=_SURFACE,
            popup_stroke=Stroke(outer=_BORDER),
            popup_item=ControlColors(
                fill=state(_SURFACE, _SURFACE_HOVERED),
                label=state(_TEXT),
            ),
            popup_selected=_INDIGO,
        ),
        enum_tile=EnumTileColors(
            container_stroke=Stroke(),
            item=ControlColors(
                fill=state(_SURFACE, _SURFACE_HOVERED, _BUTTON_PRESSED),
                label=state(_TEXT),
            ),
            selected_fill=_INVERTED,
            selected_label=_INK,
        ),
        progress=ProgressColors(value=_INDIGO, track=_SURFACE),
        checkbox=CheckboxColors(
            checked=_INDIGO,
            unchecked=_SURFACE,
            mark=_WHITE,
            stroke=Stroke(outer=_BORDER),
            label=state(_TEXT),
        ),
        text_input=TextInputColors(
            bg=state(_SURFACE, _SURFACE_HOVERED),
            stroke=Stroke(outer=_BORDER),
            text=state(_TEXT),
            selection=(*_INDIGO[:3], 0.5),
            resize_grip=state(_BORDER, _INDIGO_TEXT, _INDIGO),
        ),
        window=WindowColors(
            bg=_BG,
            stroke=Stroke(outer=_BLACK, inner=_DIVIDER, thickness=4),
        ),
    ),
    skins=StudioSkins(
        navigation=NavigationSkin(
            image=_identity(_NAV_IMAGE),
            video=_identity(_NAV_VIDEO),
            model=_identity(_NAV_MODEL),
            customer=_identity(_NAV_CUSTOMER),
            settings=_identity(_INDIGO),
            rail_selected=ControlColors(
                fill=state(_RAIL_SELECTED, _RAIL_SELECTED_HOVERED, _RAIL_SELECTED_PRESSED),
                label=state(_YELLOW),
                stroke=Stroke(outer=(*_YELLOW[:3], 0.3), thickness=2.0),
            ),
        ),
        segment=SegmentSkin(
            default=ControlColors(
                fill=state(_BUTTON, _BUTTON_HOVERED, _BUTTON_PRESSED, _SURFACE),
                label=state(_TEXT_MUTED, _TEXT, _TEXT, _TEXT_DISABLED),
            ),
            selected=_INVERTED_BUTTON,
        ),
        history=HistorySkin(
            export_button=_INDIGO_BUTTON,
            list_item_spacing=NEON_THEME.skins.history.list_item_spacing,
        ),
        header_close=ControlColors(
            fill=state(_BUTTON, _CLOSE_HOVERED, _CLOSE_PRESSED),
            label=state(_ICON_INACTIVE, _WHITE, _WHITE),
        ),
        # The workspace identity hues at full chroma, for glyphs on a dark badge plate.
        asset_type=AssetTypeColors(
            image=_rgb(18, 214, 155), video=_rgb(255, 61, 127), model=_rgb(255, 174, 0),
            audio=_rgb(140, 92, 255), group=_rgb(47, 149, 255), text=_rgb(124, 108, 255),
        ),
    ),
)
