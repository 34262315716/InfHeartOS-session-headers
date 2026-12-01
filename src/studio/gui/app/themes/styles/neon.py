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
    RadiusTokens,
    SegmentSkin,
    SliderColors,
    SpacingTokens,
    Stroke,
    StudioSkins,
    TextInputColors,
    Theme,
    WindowColors,
    state,
)

from ..const import _BLACK, _GRAY_24, _GRAY_41, _GRAY_48, _GRAY_56, _WHITE, _WHITE_OVERLAY, _TRANSPARENT, _rgb

_PRIMARY = _rgb(255, 141, 26)

_SURFACE = _GRAY_41
_SURFACE_RAISED = _GRAY_24
_SURFACE_HOVERED = _rgb(58, 62, 62)

_INPUT_BG = _GRAY_41
_OVERLAY_BAR = _rgb(32, 34, 34)
_TEXT_MUTED = _rgb(170, 176, 176)
_TEXT_DISABLED = _rgb(166, 166, 166)
_ICON_INACTIVE = _WHITE_OVERLAY
_ACCENT = _rgb(170, 235, 0)

_BUTTON = _GRAY_56
_BUTTON_HOVERED = _rgb(0, 140, 131)

_BUTTON_PRIMARY = _rgb(174, 218, 2)
_BUTTON_PRIMARY_HOVERED = _rgb(192, 255, 18)

_BUTTON_SEGMENT = _GRAY_56
_BUTTON_SEGMENT_SELECTED = _rgb(121, 72, 234, 1)

_ACCENT_HOVERED = _rgb(192, 255, 18)
_ACCENT_ACTIVE = _rgb(130, 205, 0)
_TEAL = _rgb(0, 165, 150)
_PINK = _rgb(235, 70, 120)
_CLOSE_NORMAL = _rgb(210, 215, 215)
_CLOSE_ACTIVE = _rgb(200, 35, 80)
_WARNING = _rgb(255, 195, 0)
_EXPORT = _rgb(255, 195, 0)
_EXPORT_HOVERED = _rgb(255, 140, 0)
_ON_EXPORT = _WHITE
_NAV_IMAGE = _rgb(67, 207, 124)
_NAV_VIDEO = _rgb(227, 60, 100)
_NAV_MODEL = _rgb(235, 189, 40)
_NAV_CUSTOMER = _rgb(46, 191, 104)
_NAV_SETTINGS = _rgb(255, 141, 26)
_BORDER = _GRAY_48
_DIVIDER = _GRAY_48
_DROPDOWN_PRIMARY = _PRIMARY
_SLIDER_PRIMARY = _PRIMARY
_TEXT_INPUT_RESIZE_GRIP = _rgb(227, 60, 100)
_TEXT_INPUT_RESIZE_GRIP_HOVERED = _rgb(255, 84, 126)
_TEXT_INPUT_RESIZE_GRIP_PRESSED = _rgb(190, 38, 78)

_NEON_RADIUS = RadiusTokens(
    window=18,
    panel=18,
    card=14,
    control=22,
    control_inner=14,
    pill=45,
    popup=22,
)
_NEON_SPACING = SpacingTokens(
    window_padding=(14, 14),
    panel_padding=(26, 26),
    card_padding=(10, 10),
    cell_padding=(0, 8),
    item_spacing=(14, 14),
    child_item_spacing=(10, 10),
    panel_header_cell_padding=(5.5, 5.5),
    panel_body_item_spacing=(10, 10),
)

_LEGACY_NEON_THEME = Theme(
    name="neon",
    display_name="炫彩辣椒",
    palette=Palette(
        bg_base=_GRAY_24,
        surface=_SURFACE,
        surface_raised=_SURFACE_RAISED,
        surface_hovered=_SURFACE_HOVERED,
        text=_WHITE,
        text_muted=_TEXT_MUTED,
        text_disabled=_TEXT_DISABLED,
        accent=_ACCENT,
        accent_hovered=_ACCENT_HOVERED,
        accent_active=_ACCENT_ACTIVE,
        danger=_PINK,
        warning=_WARNING,
        success=_TEAL,
        border=_BORDER,
        divider=_DIVIDER,
        overlay_bar_bg=_OVERLAY_BAR,
        input_area_bg=_INPUT_BG,
        icon_inactive=_ICON_INACTIVE,
        modal_dim=_rgb(0, 0, 0, 0.7),
    ),
    radius=_NEON_RADIUS,
    spacing=_NEON_SPACING,
    controls=ControlTheme(
        buttons=ButtonTheme(
            default=ControlColors(
                fill=state(_BUTTON, _BUTTON_HOVERED),
                label=state(_WHITE),
                stroke=Stroke(outer=_WHITE_OVERLAY, thickness=4.0),
            ),
            primary=ControlColors(
                fill=state(_BUTTON_PRIMARY, _BUTTON_PRIMARY_HOVERED),
                label=state(_BLACK),
            ),
            secondary=ControlColors(
                fill=state(_SURFACE, _SURFACE_HOVERED),
                label=state(_WHITE),
            ),
            ghost=ControlColors(
                fill=state(_TRANSPARENT),
                label=state(_WHITE),
            ),
            selected=ControlColors(
                fill=state(_TEAL),
                label=state(_WHITE),
            ),
            close=ControlColors(
                fill=state(_CLOSE_NORMAL, _PINK),
                label=state(_WHITE),
            ),
            help=ControlColors(
                fill=state(_SURFACE, _SURFACE_HOVERED),
                label=state(_ACCENT),
            ),
        ),
        slider=SliderColors(
            track=state(_TRANSPARENT, _SURFACE, (*_SLIDER_PRIMARY[:3], 0.2)),
            grab=state(_SLIDER_PRIMARY),
            label=state(_rgb(255, 255, 255, 0.8), _WHITE, _WHITE),
        ),
        dropdown=DropdownColors(
            box=ControlColors(
                fill=state(_GRAY_24, _DROPDOWN_PRIMARY),
                label=state(_WHITE),
            ),
            popup_bg=_SURFACE,
            popup_stroke=Stroke(outer=_WHITE_OVERLAY),
            popup_item=ControlColors(
                fill=state(_TRANSPARENT, _DROPDOWN_PRIMARY),
                label=state(_WHITE),
                stroke=Stroke(outer=state(_TRANSPARENT, _WHITE_OVERLAY), thickness=5),
            ),
            popup_selected=_DROPDOWN_PRIMARY,
        ),
        enum_tile=EnumTileColors(
            container_stroke=Stroke(outer=_WHITE_OVERLAY, thickness=3.0),
            item=ControlColors(
                fill=state(_SURFACE, _SURFACE_HOVERED, (*_TEAL[:3], 0.8)),
                label=state(_WHITE),
                stroke=Stroke(outer=_WHITE_OVERLAY, thickness=4.0),
            ),
            selected_fill=_TEAL,
            selected_label=_WHITE,
        ),
        progress=ProgressColors(
            value=_ACCENT,
            track=_SURFACE,
        ),
        checkbox=CheckboxColors(
            checked=_TEAL,
            unchecked=_SURFACE,
            mark=_WHITE,
            stroke=Stroke(outer=_BORDER),
            label=state(_WHITE),
        ),
        text_input=TextInputColors(
            bg=state(_INPUT_BG, _SURFACE),
            stroke=Stroke(outer=_BORDER),
            text=state(_WHITE),
            selection=(*_TEAL[:3], 0.5),
            resize_grip=state(_TEXT_INPUT_RESIZE_GRIP, _TEXT_INPUT_RESIZE_GRIP_HOVERED, _TEXT_INPUT_RESIZE_GRIP_PRESSED),
        ),
        window=WindowColors(
            bg=_GRAY_24,
            stroke=Stroke(outer=_BLACK, inner=_GRAY_48, thickness=4),
        ),
    ),
    skins=StudioSkins(
        navigation=NavigationSkin(
            image=ControlColors(
                fill=state(_NAV_IMAGE),
                label=state(_WHITE),
            ),
            video=ControlColors(
                fill=state(_NAV_VIDEO),
                label=state(_WHITE),
            ),
            model=ControlColors(
                fill=state(_NAV_MODEL),
                label=state(_WHITE),
            ),
            customer=ControlColors(
                fill=state(_NAV_CUSTOMER),
                label=state(_WHITE),
            ),
            settings=ControlColors(
                fill=state(_NAV_SETTINGS),
                label=state(_WHITE),
            ),
        ),
        segment=SegmentSkin(
            default=ControlColors(
                fill=state(_BUTTON_SEGMENT),
                label=state(_TEXT_MUTED, _WHITE),
                stroke=Stroke(outer=_WHITE_OVERLAY, thickness=3.0),
            ),
            selected=ControlColors(
                fill=state(_BUTTON_SEGMENT_SELECTED),
                label=state(_WHITE),
                stroke=Stroke(outer=_WHITE_OVERLAY, thickness=3.0),
            ),
        ),
        history=HistorySkin(
            export_button=ControlColors(
                fill=state(_EXPORT, _EXPORT_HOVERED),
                label=state(_ON_EXPORT),
            ),
            list_item_spacing=(10, 15),
        ),
        # The navigation hues at full chroma; the Chili variants keep them.
        asset_type=AssetTypeColors(
            image=_rgb(46, 224, 127), video=_rgb(255, 61, 110), model=_rgb(255, 194, 26),
            audio=_rgb(160, 107, 255), group=_rgb(47, 149, 255), text=_rgb(124, 108, 255),
        ),
    ),
)

_PULSE_BLUE = _rgb(43, 130, 230)
_PULSE_BLUE_HOVERED = _rgb(60, 146, 242)
_PULSE_BLUE_PRESSED = _rgb(38, 117, 208)
_PULSE_BUTTON = ControlColors(
    fill=state(_PULSE_BLUE, _PULSE_BLUE_HOVERED, _PULSE_BLUE_PRESSED, _GRAY_48),
    label=state(_WHITE, _WHITE, _WHITE, _TEXT_DISABLED),
)

# The legacy palette remains the source for the independently recolored variants.
_base_controls = _LEGACY_NEON_THEME.controls
_base_skins = _LEGACY_NEON_THEME.skins
NEON_THEME = replace(
    _LEGACY_NEON_THEME,
    palette=replace(
        _LEGACY_NEON_THEME.palette,
        accent=_PULSE_BLUE,
        accent_hovered=_PULSE_BLUE_HOVERED,
        accent_active=_PULSE_BLUE_PRESSED,
        success=_PULSE_BLUE,
    ),
    controls=replace(
        _base_controls,
        buttons=replace(
            _base_controls.buttons,
            default=ControlColors(
                fill=state(_BUTTON, _rgb(70, 70, 70), _GRAY_48, _GRAY_48),
                label=state(_WHITE, _WHITE, _WHITE, _TEXT_DISABLED),
            ),
            primary=_PULSE_BUTTON,
            selected=_PULSE_BUTTON,
            help=ControlColors(
                fill=state(_SURFACE, _SURFACE_HOVERED),
                label=state(_WHITE),
            ),
        ),
        dropdown=replace(
            _base_controls.dropdown,
            popup_item=ControlColors(
                fill=state(_SURFACE, _SURFACE_HOVERED),
                label=state(_WHITE),
            ),
        ),
        enum_tile=replace(
            _base_controls.enum_tile,
            container_stroke=Stroke(),
            item=ControlColors(
                fill=state(_SURFACE, _SURFACE_HOVERED),
                label=state(_WHITE),
            ),
            selected_fill=_PULSE_BLUE,
            selected_label=_WHITE,
        ),
        progress=replace(_base_controls.progress, value=_PULSE_BLUE),
        checkbox=replace(_base_controls.checkbox, checked=_PULSE_BLUE, mark=_WHITE),
        text_input=replace(_base_controls.text_input, selection=(*_PULSE_BLUE[:3], 0.5)),
    ),
    skins=replace(
        _base_skins,
        navigation=replace(
            _base_skins.navigation,
            image=_PULSE_BUTTON,
            customer=_PULSE_BUTTON,
        ),
        # Images follow the blue image navigation; groups move to cyan beside them.
        asset_type=replace(_base_skins.asset_type, image=_rgb(61, 155, 255), group=_rgb(31, 200, 214)),
        segment=SegmentSkin(
            default=ControlColors(
                fill=state(_BUTTON_SEGMENT, _rgb(70, 70, 70)),
                label=state(_TEXT_MUTED, _WHITE),
            ),
            selected=_PULSE_BUTTON,
        ),
    ),
)
