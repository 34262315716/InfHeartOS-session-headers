"""Compact permission menu; choosing a mode never executes a tool."""
from __future__ import annotations

from dataclasses import dataclass

from slimgui import imgui

from ...gui.tooltip import request_item_tooltip

from ...gui.app.themes import Theme, get_theme
from ...gui.app.themes.const import _TRANSPARENT
from ...gui.app.themes.scheme import Color, state
from ...gui.controls import Button, TextButtonStyle, text_button_style
from ...gui.paint import Vec2, draw_centered_icon
from ...gui.settings_surfaces import draw_settings_selection_rim
from ....i18n import _T
from ...gui.components.menu_trigger import draw_menu_trigger


MODES = ("ask", "auto", "full")
ICONS = {mode: "agent/permissions/" + mode for mode in MODES}
Rect = tuple[Vec2, Vec2]


def permission_label(mode: str) -> str:
    return _T({"ask": "Needs confirmation", "auto": "Auto execute", "full": "Full access"}.get(mode, "Needs confirmation"))


def permission_hint(mode: str) -> str:
    if mode == "full":
        return _T("Never asks; anything past explicit rules, protected locations or generation budgets is declined")
    if mode == "auto":
        return _T("Routine actions run automatically; spending credits, uploading data and destructive tools still ask")
    return _T("Ask for approval: reading and scene edits you can undo run automatically; other changes ask first "
              "and can be remembered for this chat")


@dataclass(frozen=True)
class _Visuals:
    theme: Theme
    row: TextButtonStyle
    selected_row: TextButtonStyle
    tints: dict[str, Color]


class PermissionControl:
    """The level's icon (and name when it fits) as a menu trigger, with an explicit three-option popup."""

    def __init__(self) -> None:
        self.trigger_rect: Rect | None = None
        self.popup_rect: Rect | None = None
        self.item_rects: dict[str, Rect] = {}
        self._visuals: _Visuals | None = None
        self._label_font: imgui.Font | None = None

    def _styles(self) -> _Visuals:
        theme = get_theme()
        if self._visuals is not None and self._visuals.theme is theme:
            return self._visuals
        palette = theme.palette
        tints = {"ask": palette.success, "auto": theme.skins.segment.selected.fill.normal, "full": palette.warning}
        row_fill = state(_TRANSPARENT, palette.surface_hovered, palette.surface)
        open_fill = state(palette.surface, palette.surface_hovered)
        if theme.name == "neon":
            selected = theme.controls.buttons.selected.fill
            idle_fill = theme.controls.buttons.default.fill
            tints = {mode: palette.text for mode in MODES}
            row_fill = state(palette.surface, selected.hovered, selected.pressed, idle_fill.disabled)
            open_fill = selected
        self._visuals = _Visuals(
            theme,
            text_button_style(row_fill, state(palette.text), rounding=theme.radius.control_inner),
            text_button_style(open_fill, state(palette.text), rounding=theme.radius.control_inner),
            tints,
        )
        return self._visuals

    def render(self, mode: str, width: float, height: float, *, label: str = "", inherited: bool = False,
               label_font: imgui.Font | None = None) -> tuple[bool, str]:
        """Draw the trigger (the level's icon, ``label`` when it fits, the arrow) and, while open, its popup."""
        self.trigger_rect = None
        self.popup_rect = None
        self.item_rects.clear()
        self._label_font = label_font
        mode = mode if mode in MODES else "ask"
        height = max(1.0, height)
        visuals = self._styles()
        popup_id = "##AgentPermissionMenu"
        is_open = imgui.is_popup_open(popup_id)
        tint = visuals.theme.palette.text_muted if inherited else visuals.tints[mode]
        clicked, self.trigger_rect = draw_menu_trigger(
            "##AgentPermissionSelect", label, ICONS[mode], size=(max(1.0, width), height), icon_color=tint,
            opened=is_open, enabled=not inherited)
        if imgui.is_item_hovered(imgui.HoveredFlags.ALLOW_WHEN_DISABLED):
            hint = (_T("This subtask inherits permissions from the main chat") if inherited else permission_hint(mode))
            request_item_tooltip(permission_label(mode) + "\n" + hint)
        if clicked and not inherited:
            imgui.open_popup(popup_id)
        if not is_open and not clicked:
            return False, mode
        return self._draw_popup(popup_id, mode, height, inherited=inherited)

    def _draw_popup(self, popup_id: str, mode: str, side: float, *, inherited: bool) -> tuple[bool, str]:
        visuals = self._styles()
        theme = visuals.theme
        font_size = imgui.get_font_size()
        padding = max(8.0, font_size * .6)
        viewport = imgui.get_main_viewport()
        width = min(max(side * 9.5, font_size * 20.0), max(1.0, viewport.work_size[0] - 2 * padding))
        imgui.set_next_window_size((width, 0.0))
        imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, theme.radius.popup)
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0.0)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (padding, padding))
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (0.0, padding * .5))
        imgui.push_style_color(imgui.Col.POPUP_BG, theme.controls.dropdown.popup_bg)
        try:
            if not imgui.begin_popup(popup_id):
                return False, mode
            try:
                # A host/session change must not leave an editable root menu on a child.
                if inherited:
                    imgui.close_current_popup()
                    return False, mode
                lo = tuple(imgui.get_window_pos())
                size = tuple(imgui.get_window_size())
                self.popup_rect = (lo, (lo[0] + size[0], lo[1] + size[1]))
                for value in MODES:
                    if self._draw_option(value, selected=value == mode, side=side, padding=padding):
                        imgui.close_current_popup()
                        return value != mode, value
                return False, mode
            finally:
                imgui.end_popup()
        finally:
            imgui.pop_style_color()
            imgui.pop_style_var(4)

    def _draw_option(self, mode: str, *, selected: bool, side: float, padding: float) -> bool:
        visuals = self._styles()
        width = imgui.get_content_region_avail()[0]
        text_size = imgui.get_font_size()
        hint_size = text_size * .85
        icon_size = side * .5
        text_x = padding + icon_size + padding
        text_width = max(1.0, width - text_x - icon_size - 2 * padding)
        hint = permission_hint(mode)
        font = imgui.get_font()
        # get_font_size() is already scaled. PushFont expects the base size;
        # keep measurement and explicit DrawList rendering in the same pixels.
        style = imgui.get_style()
        font_scale = max(.001, style.font_scale_main * style.font_scale_dpi)
        imgui.push_font(font, hint_size / font_scale)
        try:
            hint_size = imgui.get_font_size()
            hint_height = imgui.calc_text_size(hint, wrap_width=text_width)[1]
        finally:
            imgui.pop_font()
        height = padding * 2 + text_size + padding * .4 + hint_height
        clicked = Button(visuals.selected_row if selected else visuals.row, "##permission_" + mode).size(width, height).sound("switch").render("")
        lo, hi = tuple(imgui.get_item_rect_min()), tuple(imgui.get_item_rect_max())
        self.item_rects[mode] = (lo, hi)
        dl = imgui.get_window_draw_list()
        if (visuals.theme.name == "neon" and not selected
                and (imgui.is_item_hovered() or imgui.is_item_active())):
            draw_settings_selection_rim(dl, lo, hi, radius=visuals.theme.radius.control_inner)
        icon_lo = (lo[0] + padding, lo[1] + padding)
        draw_centered_icon(dl, icon_lo, (icon_lo[0] + icon_size, icon_lo[1] + text_size),
                           ICONS[mode], (icon_size, icon_size), visuals.tints[mode])
        label_pos = (lo[0] + text_x, lo[1] + padding)
        dl.add_text(self._label_font or font, text_size, label_pos,
                    imgui.get_color_u32(visuals.theme.palette.text), permission_label(mode))
        hint_pos = (label_pos[0], label_pos[1] + text_size + padding * .4)
        # The three-argument binding cannot apply wrap_width. Select the
        # explicit-font overload used by the wrapped-text measurement above.
        hint_color = (visuals.theme.palette.text if visuals.theme.name == "neon"
                      and (selected or imgui.is_item_hovered() or imgui.is_item_active())
                      else visuals.theme.palette.text_muted)
        dl.add_text(font, hint_size, hint_pos, imgui.get_color_u32(hint_color),
                    hint, text_width)
        if selected:
            center = (hi[0] - padding - icon_size * .5, lo[1] + padding + text_size * .5)
            half = icon_size * .3
            dl.add_polyline(((center[0] - half, center[1]), (center[0] - half * .2, center[1] + half * .65),
                             (center[0] + half, center[1] - half * .65)),
                            imgui.get_color_u32(visuals.theme.palette.text), imgui.DrawFlags.NONE,
                            max(1.5, text_size * .09))
        return clicked
