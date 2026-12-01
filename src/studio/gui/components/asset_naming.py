"""Asset folder and naming controls shared by the browser and native gallery."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from collections.abc import Iterator

from slimgui import imgui

from ....i18n import _T
from ..app.themes.asset_browser import asset_browser_colors
from ..asset_browser_chrome import draw_browser_button, draw_browser_icon_button
from ..asset_filter_controls import ChoiceRow, draw_choice_row, draw_filter_field
from ..material_symbols import material_icon
from ..paint import draw_centered_icon, draw_ellipsized_text
from ..texture import TexturePool
from ..tooltip import request_item_tooltip

Rect = tuple[float, float, float, float]


def record(rects: dict[str, Rect], key: str) -> None:
    lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
    rects[key] = (*lo, hi[0] - lo[0], hi[1] - lo[1])


@contextmanager
def asset_dialog_style(unit: float) -> Iterator[None]:
    colors = asset_browser_colors()
    imgui.push_style_color(imgui.Col.POPUP_BG, (*colors["inspector"][:3], 1))
    imgui.push_style_color(imgui.Col.BORDER, colors["border"])
    imgui.push_style_color(imgui.Col.MODAL_WINDOW_DIM_BG, (0, 0, 0, .55))
    imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, 14 * unit)
    imgui.push_style_var(imgui.StyleVar.WINDOW_ROUNDING, 14 * unit)
    imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (16 * unit, 16 * unit))
    imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (8 * unit, 10 * unit))
    try:
        yield
    finally:
        imgui.pop_style_var(4)
        imgui.pop_style_color(3)


def draw_name_selection(ident: str, selected: int, total: int, pending: int, eligible: int, width: float, *,
                        unit: float, rects: dict[str, Rect]) -> str:
    start = imgui.get_cursor_screen_pos()
    automatic = _T("Automatic selection")
    button_width = min(width * .5, max(118 * unit, imgui.calc_text_size(automatic)[0] + 24 * unit))
    all_selected = selected >= eligible and eligible > 0
    label = _T("Deselect all" if all_selected else "Select all")
    result = ""
    imgui.begin_disabled(not eligible and not selected)
    if draw_choice_row(ident + ":all", ChoiceRow(label, all_selected,
                       mixed=selected > 0 and not all_selected), max(28 * unit, width - button_width - 12 * unit), unit=unit):
        result = "clear" if all_selected else "all"
    record(rects, ident + ":all")
    imgui.end_disabled()
    imgui.set_cursor_screen_pos((start[0] + width - button_width, start[1]))
    if draw_browser_button(ident + ":automatic", automatic, button_width, unit=unit, quiet=True, height=29):
        result = "automatic"
    record(rects, ident + ":automatic")
    imgui.set_cursor_screen_pos((start[0], start[1] + 35 * unit))
    imgui.text_disabled(_T("Selected {selected} / {total} · Review {pending}").format(
        selected=selected, total=total, pending=pending))
    return result


def draw_asset_dialog_header(ident: str, title: str, width: float, *, unit: float,
                             icon: str, rects: dict[str, Rect]) -> bool:
    lo = imgui.get_cursor_screen_pos()
    draw, colors = imgui.get_window_draw_list(), asset_browser_colors()
    draw_centered_icon(draw, lo, (lo[0] + 22 * unit, lo[1] + 30 * unit), icon,
                       (18 * unit, 18 * unit), colors["text"])
    draw_ellipsized_text(draw, (lo[0] + 30 * unit, lo[1]), (lo[0] + width - 36 * unit, lo[1] + 30 * unit),
                         _T(title), colors["text"], align=(0, .5))
    imgui.set_cursor_screen_pos((lo[0] + width - 28 * unit, lo[1]))
    closed = draw_browser_icon_button(ident + ":close", material_icon("close"), "Close", unit=unit)
    record(rects, ident + ":close")
    imgui.set_cursor_screen_pos((lo[0], lo[1] + 43 * unit))
    return closed


def draw_asset_select(ident: str, value: str, choices: tuple[tuple[str, str], ...], width: float, *,
                      unit: float, rects: dict[str, Rect], icon: str = "") -> str:
    label = dict(choices).get(value, value)
    start = imgui.get_cursor_screen_pos()
    if draw_browser_button(ident, label, width, unit=unit, icon=icon, height=36, radius=7):
        imgui.open_popup(ident + ":choices")
    record(rects, ident)
    draw_centered_icon(imgui.get_window_draw_list(), (start[0] + width - 22 * unit, start[1]),
        (start[0] + width - 5 * unit, start[1] + 36 * unit), material_icon("expand"),
        (12 * unit, 12 * unit), asset_browser_colors()["muted"])
    with asset_dialog_style(unit):
        imgui.set_next_window_size_constraints((max(1, width), 0), (max(1, width + 32 * unit), 300 * unit))
        if imgui.begin_popup(ident + ":choices"):
            try:
                for key, text in choices:
                    if draw_choice_row(ident + ":" + key, ChoiceRow(text, value == key),
                                       max(1, imgui.get_content_region_avail()[0]), unit=unit):
                        value = key
                        imgui.close_current_popup()
                    record(rects, ident + ":" + key)
            finally:
                imgui.end_popup()
    return value


@dataclass
class FolderForm:
    name: str = ""
    parent: str = ""
    error: str = ""
    focus: bool = False


def draw_folder_form(ident: str, state: FolderForm, parents: tuple[tuple[str, str], ...], width: float,
                     *, unit: float, rects: dict[str, Rect], editing: bool = False,
                     smart: bool = False) -> str:
    action = ""
    title = "Edit folder" if editing else "Save smart collection" if smart else "New folder"
    if draw_asset_dialog_header(ident, title, width, unit=unit, icon=material_icon("groups"), rects=rects):
        action = "cancel"
    imgui.text_disabled(_T("Name"))
    if state.focus:
        imgui.set_keyboard_focus_here()
        state.focus = False
    changed, state.name = draw_filter_field("##" + ident + ":name", state.name, "Folder name", width, unit=unit, height=36, radius=7)
    record(rects, ident + ":name")
    enter = (imgui.is_item_active() or imgui.is_item_deactivated()) and (
        imgui.is_key_pressed(imgui.Key.KEY_ENTER, False) or imgui.is_key_pressed(imgui.Key.KEY_KEYPAD_ENTER, False))
    if changed:
        state.error = ""
    imgui.text_disabled(_T("Location"))
    state.parent = draw_asset_select(ident + ":parent", state.parent, parents, width,
                                    unit=unit, rects=rects, icon=material_icon("groups"))
    if state.error:
        imgui.push_style_color(imgui.Col.TEXT, asset_browser_colors()["danger"])
        imgui.text_wrapped(_T(state.error))
        imgui.pop_style_color()
    imgui.dummy((1, 8 * unit))
    y, x = imgui.get_cursor_screen_pos()[1], imgui.get_cursor_screen_pos()[0]
    primary = _T("Save" if editing else "Save collection" if smart else "Create folder")
    submit_width = min(width * .64, max(116 * unit, imgui.calc_text_size(primary)[0] + 24 * unit))
    cancel_width = max(56 * unit, width - submit_width - 8 * unit)
    if draw_browser_button(ident + ":cancel", _T("Cancel"), cancel_width, unit=unit, quiet=True, height=36, radius=7):
        action = "cancel"
    record(rects, ident + ":cancel")
    imgui.set_cursor_screen_pos((x + cancel_width + 8 * unit, y))
    imgui.begin_disabled(not state.name.strip())
    if draw_browser_button(ident + ":save", primary, submit_width, unit=unit, tone="primary", height=36, radius=7) or enter and state.name.strip():
        action = "save"
    record(rects, ident + ":save")
    imgui.end_disabled()
    if editing:
        if draw_browser_button(ident + ":delete", _T("Delete folder"), width, unit=unit, quiet=True, height=30):
            action = "delete"
        record(rects, ident + ":delete")
    return action


@dataclass(frozen=True)
class NameRow:
    key: str
    before: str
    after: str
    selected: bool
    status: str = ""
    preview: str = ""
    enabled: bool = True
    warning: bool = False


def draw_name_row(ident: str, row: NameRow, width: float, *, unit: float,
                   rects: dict[str, Rect]) -> tuple[bool, str, bool]:
    start = imgui.get_cursor_screen_pos()
    colors, draw = asset_browser_colors(), imgui.get_window_draw_list()
    narrow = width < 590 * unit
    height = (94 if narrow else 64) * unit
    imgui.begin_disabled(not row.enabled)
    toggled = draw_choice_row(ident + ":selected", ChoiceRow("", row.selected), 28 * unit, unit=unit)
    record(rects, ident + ":selected")
    imgui.end_disabled()
    before_x = start[0] + 34 * unit
    before_width = (width - 115 * unit) if narrow else width * .39 - 34 * unit
    if row.preview and not narrow:
        tex = TexturePool.get_tex_id_async(row.preview, max_dimension=128)
        texture = TexturePool.get_tex(tex)
        if texture and texture.width and texture.height:
            ratio = min(32 * unit / texture.width, 40 * unit / texture.height)
            lo = (before_x, start[1] + 10 * unit)
            draw.add_image(tex, lo, (lo[0] + texture.width * ratio, lo[1] + texture.height * ratio))
        before_x += 40 * unit
        before_width -= 40 * unit
    draw_ellipsized_text(draw, (before_x, start[1]), (before_x + max(1, before_width), start[1] + (30 if narrow else 56) * unit),
                         row.before, colors["muted"], align=(0, .5))
    status_x = start[0] + width - 82 * unit
    draw_ellipsized_text(draw, (status_x, start[1]), (start[0] + width, start[1] + (30 if narrow else 56) * unit),
                         _T(row.status), colors["danger"] if row.warning else colors["muted"], align=(1, .5))
    imgui.set_cursor_screen_pos((status_x, start[1]))
    imgui.invisible_button(ident + ":status", (82 * unit, (30 if narrow else 56) * unit))
    if row.status and imgui.is_item_hovered():
        request_item_tooltip(_T(row.status))
    if not narrow:
        draw_centered_icon(draw, (start[0] + width * .39, start[1]), (start[0] + width * .39 + 20 * unit, start[1] + 56 * unit),
                           material_icon("next"), (14 * unit, 14 * unit), colors["muted"])
    input_x = start[0] + (34 * unit if narrow else width * .43)
    input_width = width - 34 * unit if narrow else width * .57 - 92 * unit
    imgui.set_cursor_screen_pos((input_x, start[1] + (38 if narrow else 10) * unit))
    imgui.begin_disabled(not row.enabled)
    changed, value = draw_filter_field("##" + ident + ":name", row.after, "New name", max(1, input_width), unit=unit, height=36, radius=7)
    record(rects, ident + ":name")
    imgui.end_disabled()
    draw.add_line((start[0], start[1] + height - 1), (start[0] + width, start[1] + height - 1), imgui.get_color_u32(colors["line"]))
    imgui.set_cursor_screen_pos((start[0], start[1] + height))
    imgui.dummy((0, 0))
    return toggled, value, changed
