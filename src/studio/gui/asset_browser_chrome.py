"""Compact brand/drag/action row shared by the asset browser and gallery."""
from __future__ import annotations

from dataclasses import dataclass

from slimgui import imgui

from ...i18n import _T
from .app.themes import get_theme
from .app.themes.asset_browser import asset_browser_colors
from .app.themes.presentation import is_palette_theme
from .paint import draw_centered_icon, draw_ellipsized_text, draw_smooth_rect, draw_smooth_rect_filled
from .app.style_scopes import StyleScope, push_text_input
from .material_symbols import material_icon
from .header_close import draw_header_close_button
from .panel_resize import draw_window_drag_handle
from .widgets import CustomWidgets
from .effects_policy import reduced_motion
from .hover_scale import lerp_rgba
from .app.themes.scheme import Color
from .tooltip import request_item_tooltip
from .refresh_icon_button import draw_refresh_icon_visual
from .control_glyphs import draw_control_glyph
from .settings_surfaces import draw_settings_selection


_FEEDBACK: dict[int, tuple[int, float]] = {}
_FEEDBACK_FRAME = -1
_ITEM_DISABLED = 1 << 10
# Navigation rows and the window brand share one column: rows sit inside the
# sidebar's horizontal padding, an icon slot, then the label (design units).
BROWSER_SIDEBAR_PADDING = 8.0
_NAV_ICON_LEFT = 3.0
_NAV_ICON_RIGHT = 27.0
_NAV_LABEL_GAP = 4.0


def browser_button_feedback(ident: str, base: Color, *, active: bool = False) -> Color:
    """120ms feedback using native item ownership, also for circular navigation."""
    global _FEEDBACK_FRAME
    frame, key = imgui.get_frame_count(), imgui.get_id(ident)
    if frame != _FEEDBACK_FRAME:
        for stale in [key for key, value in _FEEDBACK.items() if value[0] < frame - 1]:
            del _FEEDBACK[stale]
        _FEEDBACK_FRAME = frame
    previous = _FEEDBACK.get(key, (frame, 0.0))[1]
    hovered = imgui.is_item_hovered()
    target = 1.0 if hovered else 0.0
    amount = target if reduced_motion() else previous + max(-imgui.get_io().delta_time / .12,
        min(imgui.get_io().delta_time / .12, target - previous))
    _FEEDBACK[key] = frame, amount
    colors = asset_browser_colors()
    # Preserve vivid action fills while making both hover and press observable.
    fill = lerp_rgba(base, colors["text"], amount * (.20 if active else .12))
    return lerp_rgba(fill, colors["bg"], .18) if imgui.is_item_active() else fill


def browser_popup_surface() -> StyleScope:
    """Asset-library popup shell: theme popup radius on the library's surface colours.

    Push before ``begin_popup``; ImGui reads popup rounding, background and
    border when the popup window begins.
    """
    colors = asset_browser_colors()
    rounding = get_theme().radius.popup

    def push() -> None:
        imgui.push_style_var(imgui.StyleVar.POPUP_ROUNDING, rounding)
        imgui.push_style_color(imgui.Col.POPUP_BG, colors["inspector"])
        imgui.push_style_color(imgui.Col.BORDER, colors["line"])

    def pop() -> None:
        imgui.pop_style_color(2)
        imgui.pop_style_var(1)

    return StyleScope(push, pop)

@dataclass(frozen=True)
class BrowserChromeResult:
    drag: tuple[float, float]
    action: str
    title: tuple[float, float, float, float]
    actions: dict[str, tuple[float, float, float, float]]


@dataclass(frozen=True)
class BrowserToolbarResult:
    search_changed: bool
    search: str
    action: str
    controls: dict[str, tuple[float, float, float, float]]
    drag: tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True)
class BrowserProperty:
    label: str
    value: str


def draw_browser_properties(fields: tuple[BrowserProperty, ...], width: float, *, unit: float) -> None:
    """Reserve 23 units per key/value row; full values remain available on hover.

    The label column fits the widest translated label (between 58 units and
    40% of the width) so localized labels stay readable and values align.
    """
    colors = asset_browser_colors()
    draw = imgui.get_window_draw_list()
    labels = tuple(_T(field.label) for field in fields)
    widest = max((imgui.calc_text_size(label)[0] for label in labels), default=0.)
    column = min(max(58 * unit, widest), max(58 * unit, width * .4))
    for field, label in zip(fields, labels):
        lo = imgui.get_cursor_screen_pos()
        hi = (lo[0] + width, lo[1] + 23 * unit)
        CustomWidgets.invisible_button("##property:" + field.label, (width, 23 * unit))
        if imgui.is_item_hovered():
            draw.add_rect_filled((lo[0] - 4 * unit, lo[1]), (hi[0] + 4 * unit, hi[1]),
                                 imgui.get_color_u32(colors["hover"]), 4 * unit)
            request_item_tooltip(field.value)
        draw_ellipsized_text(draw, lo, (lo[0] + column, hi[1]), label, colors["muted"], align=(0, .5))
        draw_ellipsized_text(draw, (lo[0] + column + 7 * unit, lo[1]), hi,
                            field.value, colors["text"], align=(0, .5))
        imgui.set_cursor_screen_pos((lo[0], hi[1]))
    if fields:
        # Rows abut without item spacing, so the last move is a bare SetCursorPos that can pass the
        # pixel-truncated CursorMaxPos by a fraction; ImGui asserts on that at EndGroup/End. A
        # zero-spacing dummy submits the position as an item instead.
        imgui.push_style_var(imgui.StyleVar.ITEM_SPACING, (imgui.get_style().item_spacing[0], 0))
        imgui.dummy((0, 0))
        imgui.pop_style_var()


@dataclass(frozen=True)
class BrowserSliderResult:
    value: float
    changed: bool


def draw_browser_slider(ident: str, value: float, low: float, high: float, width: float, *,
                        unit: float, tooltip: str = "", height: float = 28, tone: str = "",
                        gradient: tuple[Color, Color] | None = None) -> BrowserSliderResult:
    """Thin track and round thumb; native focus, drag and arrow-key ownership."""
    colors = asset_browser_colors()
    CustomWidgets.invisible_button(ident, (width, height * unit), flags=imgui.ButtonFlags.ENABLE_NAV,
                                   play_sound=False, hover_sound=False)
    lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
    hovered, active = imgui.is_item_hovered(), imgui.is_item_active()
    left, right = lo[0] + 5 * unit, max(lo[0] + 6 * unit, hi[0] - 5 * unit)
    previous = value
    if active and imgui.is_mouse_down(imgui.MouseButton.LEFT):
        value = low + min(1, max(0, (imgui.get_io().mouse_pos[0] - left) / (right - left))) * (high - low)
    if imgui.is_item_focused():
        step = (high - low) / 100
        if imgui.is_key_pressed(imgui.Key.KEY_LEFT_ARROW):
            value -= step
        if imgui.is_key_pressed(imgui.Key.KEY_RIGHT_ARROW):
            value += step
    value = min(high, max(low, value))
    draw = imgui.get_window_draw_list()
    cy = (lo[1] + hi[1]) / 2
    x = left + (value - low) / max(.001, high - low) * (right - left)
    draw.add_line((left, cy), (right, cy), imgui.get_color_u32(colors["track"]), 2 * unit)
    if gradient is not None:
        warm, cool = (imgui.get_color_u32(color) for color in gradient)
        draw.add_rect_filled_multi_color((left,cy-2*unit),(right,cy+2*unit),warm,cool,cool,warm)
    else:
        draw.add_line((left, cy), (x, cy), imgui.get_color_u32(colors[tone] if tone else colors["muted"]), 2 * unit)
    draw.add_circle_filled((x, cy), (5 if active or hovered else 4) * unit,
                           imgui.get_color_u32(colors["text"]))
    if tooltip and (hovered or active):
        request_item_tooltip(_T(tooltip) + f"  {value:.0f}")
    return BrowserSliderResult(value, value != previous)


THUMBNAIL_SIZE_BAR_HEIGHT = 22.0


@dataclass(frozen=True)
class ThumbnailSizeBarResult:
    value: float
    changed: bool
    refresh: bool
    # Screen rect of the more button when it was clicked; anchors its menu.
    more: tuple[tuple[float, float], tuple[float, float]] | None = None


def _draw_thumbnail_size_icon(ident: str, x: float, y: float, width: float, *, large: bool,
                              unit: float, enabled: bool) -> bool:
    """The asset footer's size glyphs (grid, single card); either resets the size, lit on hover when it can."""
    colors = asset_browser_colors()
    height = THUMBNAIL_SIZE_BAR_HEIGHT * unit
    imgui.set_cursor_screen_pos((x, y))
    clicked = CustomWidgets.invisible_button(ident, (width, height), flags=imgui.ButtonFlags.ENABLE_NAV)
    hovered = enabled and imgui.is_item_hovered()
    tint = colors["text"] if hovered else colors["muted"]
    draw = imgui.get_window_draw_list()
    if large:
        cx, cy, half = x + width / 2, y + height / 2, 5 * unit
        draw.add_rect((cx - half, cy - half), (cx + half, cy + half), imgui.get_color_u32(tint), 2 * unit)
    else:
        draw_centered_icon(draw, (x, y), (x + width, y + height), material_icon("cards"), (14 * unit, 14 * unit), tint)
    if hovered:
        request_item_tooltip(_T("Reset thumbnail size"))
    return clicked and enabled


def draw_thumbnail_size_bar(ident: str, value: float, low: float, high: float, default: float,
                            width: float, *, unit: float, refresh_tooltip: str = "Refresh",
                            refreshed: bool = False) -> ThumbnailSizeBarResult:
    """Grid glyph, slider, card glyph, refresh and more on one compact row.

    Either glyph resets the size to ``default``. The caller owns the value,
    its persistence, what refresh reloads and the more menu; ``refresh_tooltip``
    names what it reloads and ``refreshed`` swaps the refresh glyph for a done tick.
    """
    colors = asset_browser_colors()
    height = THUMBNAIL_SIZE_BAR_HEIGHT * unit
    start = imgui.get_cursor_screen_pos()
    small, large, gap = 16 * unit, 16 * unit, 4 * unit
    refresh_width = height
    slider_width = max(24 * unit, width - small - large - refresh_width * 2 - gap * 3)
    can_reset = abs(value - default) >= .5
    reset = _draw_thumbnail_size_icon(ident + ":small", start[0], start[1], small, large=False, unit=unit,
                                      enabled=can_reset)
    imgui.set_cursor_screen_pos((start[0] + small + gap, start[1]))
    result = draw_browser_slider(ident, value, low, high, slider_width, unit=unit,
                                 tooltip="Thumbnail size", height=THUMBNAIL_SIZE_BAR_HEIGHT)
    large_x = start[0] + small + gap * 2 + slider_width
    reset = _draw_thumbnail_size_icon(ident + ":large", large_x, start[1], large, large=True, unit=unit,
                                      enabled=can_reset) or reset
    refresh_x = large_x + large + gap
    imgui.set_cursor_screen_pos((refresh_x, start[1]))
    refresh = CustomWidgets.invisible_button(ident + ":refresh", (refresh_width, height),
                                             flags=imgui.ButtonFlags.ENABLE_NAV)
    hovered = imgui.is_item_hovered()
    if hovered or imgui.is_item_active():
        imgui.get_window_draw_list().add_rect_filled((refresh_x, start[1]), (refresh_x + refresh_width, start[1] + height),
                                                     imgui.get_color_u32(colors["hover"]), 5 * unit)
    if refreshed:
        draw_control_glyph(imgui.get_window_draw_list(), "tick", (refresh_x, start[1]),
                           (refresh_x + refresh_width, start[1] + height), colors["accent"],
                           icon_size=15 * unit, thickness=2 * unit)
    else:
        draw_refresh_icon_visual(ident + ":refresh", material_icon("refresh"), refresh_x + refresh_width / 2,
                                 start[1] + height / 2, 15 * unit, hovered=hovered,
                                 tint_col=colors["text"] if hovered else colors["muted"])
    if hovered:
        request_item_tooltip(_T("Refreshed") if refreshed else _T(refresh_tooltip))
    more_x = refresh_x + refresh_width
    imgui.set_cursor_screen_pos((more_x, start[1]))
    more_clicked = CustomWidgets.invisible_button(ident + ":more", (refresh_width, height),
                                                  flags=imgui.ButtonFlags.ENABLE_NAV)
    more_lo, more_hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
    hovered = imgui.is_item_hovered()
    if hovered or imgui.is_item_active():
        imgui.get_window_draw_list().add_rect_filled(more_lo, more_hi, imgui.get_color_u32(colors["hover"]), 5 * unit)
    draw_centered_icon(imgui.get_window_draw_list(), more_lo, more_hi, material_icon("more"),
                       (15 * unit, 15 * unit), colors["text"] if hovered else colors["muted"])
    if hovered:
        request_item_tooltip(_T("More"))
    more = ((more_lo[0], more_lo[1]), (more_hi[0], more_hi[1])) if more_clicked else None
    imgui.set_cursor_screen_pos((start[0], start[1] + height))
    if reset:
        return ThumbnailSizeBarResult(default, True, refresh, more)
    return ThumbnailSizeBarResult(result.value, result.changed, refresh, more)


def draw_browser_footer(ident: str, width: float, count: int, thumbnail: float, *, unit: float,
                        selected: int = 0) -> float:
    """39-unit footer; quiet count, selection and continuous thumbnail control."""
    colors = asset_browser_colors()
    start = imgui.get_cursor_screen_pos()
    draw = imgui.get_window_draw_list()
    draw.add_line(start, (start[0] + width, start[1]), imgui.get_color_u32(colors["line"]))
    caption = _T("{count} assets").format(count=count)
    if selected:
        caption += " · " + _T("{count} selected assets").format(count=selected)
    draw_ellipsized_text(draw, (start[0], start[1]), (start[0] + max(0, width - 142 * unit), start[1] + 39 * unit),
                         caption, colors["muted"], align=(0, .5))
    imgui.set_cursor_screen_pos((start[0] + max(0, width - 132 * unit), start[1] + 5 * unit))
    draw_centered_icon(draw, (start[0] + width - 148 * unit, start[1]),
                       (start[0] + width - 132 * unit, start[1] + 39 * unit),
                       material_icon("cards"), (14 * unit, 14 * unit), colors["muted"])
    result = draw_browser_slider(ident, thumbnail, 120, 260, 110 * unit, unit=unit, tooltip="Preview size")
    draw.add_rect((start[0] + width - 12 * unit, start[1] + 14 * unit),
                  (start[0] + width - 2 * unit, start[1] + 24 * unit), imgui.get_color_u32(colors["muted"]), 2 * unit)
    imgui.set_cursor_screen_pos((start[0], start[1] + 39 * unit))
    return result.value


RETURN_KEY = "return"
ESCAPE_KEY = "escape"


def key_cap_width(key: str, *, unit: float) -> float:
    """The width of a solid key cap: "Esc" as text, the return key as a drawn arrow."""
    if key == RETURN_KEY:
        return 30 * unit
    return max(30 * unit, imgui.calc_text_size(_T("Esc") if key == ESCAPE_KEY else key)[0] + 14 * unit)


def draw_key_cap(draw: imgui.DrawList, lo: tuple[float, float], key: str, tint: Color, *, unit: float,
                 strong: bool = False) -> None:
    """A filled key cap without an outline at ``lo`` (its top left), 24 units tall.

    The UI font has no return-key glyph, so the return key is drawn as an arrow.
    ``strong`` is the cap on a filled (primary) button: a lighter fill.
    """
    width, height = key_cap_width(key, unit=unit), 24 * unit
    hi = (lo[0] + width, lo[1] + height)
    draw.add_rect_filled(lo, hi, imgui.get_color_u32((*tint[:3], .30 if strong else .16)), 6 * unit)
    color = imgui.get_color_u32(tint)
    if key == RETURN_KEY:
        cx, cy = (lo[0] + hi[0]) * .5, (lo[1] + hi[1]) * .5
        right, top, left = cx + 6 * unit, cy - 5 * unit, cx - 6 * unit
        stroke = 1.8 * unit
        draw.add_polyline(((right, top), (right, cy + 1 * unit), (left, cy + 1 * unit)), color,
                          imgui.DrawFlags.NONE, thickness=stroke)
        draw.add_polyline(((left + 3.5 * unit, cy - 2.5 * unit), (left, cy + 1 * unit),
                           (left + 3.5 * unit, cy + 4.5 * unit)), color, imgui.DrawFlags.NONE, thickness=stroke)
        return
    text = _T("Esc") if key == ESCAPE_KEY else key
    size = imgui.calc_text_size(text)
    draw.add_text((lo[0] + (width - size[0]) * .5, lo[1] + (height - size[1]) * .5), color, text)


def browser_button_width(label: str, *, unit: float, key_cap: str = "", minimum: float = 0.0) -> float:
    """The width a ``draw_browser_button`` needs for its label and key cap, with side padding."""
    text = imgui.calc_text_size(label)[0]
    cap = key_cap_width(key_cap, unit=unit) + 10 * unit if key_cap else 0.0
    return max(minimum, text + cap + 36 * unit)


def draw_browser_button(ident: str, label: str, width: float, *, unit: float, tone: str = "",
                        icon: str = "", active: bool = False, height: float = 28, quiet: bool = False,
                        radius: float = 5, icon_tint: Color | None = None, key_cap: str = "") -> bool:
    """Tones: ``primary``/``import_action`` the main action, ``reference_action``
    a confirmation, ``emphasis`` a panel's one emphasized action, ``link`` a
    text action and ``danger``. Untoned buttons are the neutral secondary.

    ``key_cap`` (``RETURN_KEY``, ``ESCAPE_KEY`` or a short key name) draws a solid
    key cap after the label; the two are centered together."""
    colors = asset_browser_colors()
    clicked = CustomWidgets.invisible_button(ident, (width, height * unit), flags=imgui.ButtonFlags.ENABLE_NAV)
    lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
    hovered = imgui.is_item_hovered()
    pressed = imgui.is_item_active()
    draw = imgui.get_window_draw_list()
    neon_disabled = get_theme().name == "neon" and bool(imgui.get_item_flags() & _ITEM_DISABLED)
    neon_highlight = (get_theme().name == "neon" and not neon_disabled and tone != "danger" and
                      (active or hovered or pressed or tone in {"primary", "import_action"}))
    if neon_highlight:
        fill = colors["primary_pressed"] if pressed else colors["primary_hover"] if hovered else colors["primary"]
        draw_settings_selection(draw, lo, hi, selected=True, radius=radius * unit,
                                inset=2 * unit, inner_radius=max(0, radius - 2) * unit,
                                thickness=unit, accent=fill)
    else:
        if neon_disabled:
            base: Color | None = colors["chip"]
        elif tone == "link":
            base = colors["button_hover"] if hovered else None
        elif tone == "danger":
            base = colors["danger_action"]
        elif tone:
            base = colors[tone]
        else:
            base = colors["button_on"] if active else colors["button_hover"] if hovered else colors["chip"]
        if base is not None and (not quiet or hovered or active):
            fill = browser_button_feedback(ident, base, active=active or bool(tone))
            draw.add_rect_filled(lo, hi, imgui.get_color_u32(fill), radius * unit)
            if tone == "emphasis" and colors["emphasis_edge"][3] > 0:
                draw.add_rect(lo, hi, imgui.get_color_u32(colors["emphasis_edge"]), radius * unit, thickness=unit)
    if neon_disabled:
        tint = colors["muted"]
    elif neon_highlight:
        tint = colors["on_primary"]
    elif tone in {"primary", "import_action"}:
        tint = colors["on_primary_pressed"] if pressed else colors["on_primary"]
    elif tone in {"emphasis", "link"}:
        tint = colors["on_emphasis" if tone == "emphasis" else "link"]
    elif tone:
        tint = colors["on_action"]
    else:
        tint = colors["on_button_on"] if active else colors["muted"] if quiet else colors["text"]
    text_lo = lo
    if icon:
        glyph = tint
        if not neon_highlight and not neon_disabled:
            glyph = icon_tint if icon_tint is not None else colors["emphasis_icon"] if tone == "emphasis" else tint
        draw_centered_icon(draw, (lo[0] + 8 * unit, lo[1]), (lo[0] + 27 * unit, hi[1]),
                           icon, (18 * unit, 18 * unit), glyph)
        text_lo = (lo[0] + 27 * unit, lo[1])
    if key_cap:
        cap_w, gap = key_cap_width(key_cap, unit=unit), 10 * unit
        text_w = imgui.calc_text_size(label)[0]
        group = text_w + gap + cap_w
        left = max(text_lo[0] + 8 * unit, (text_lo[0] + hi[0] - group) * .5)
        label_hi = (min(hi[0] - cap_w - gap - 8 * unit, left + text_w + 1.0), hi[1])
        draw_ellipsized_text(draw, (left, lo[1]), label_hi, label, tint, align=(0., .5))
        draw_key_cap(draw, (label_hi[0] + gap, (lo[1] + hi[1]) * .5 - 12 * unit), key_cap, tint, unit=unit,
                     strong=bool(tone) and tone not in {"link", "danger"})
        return clicked
    draw_ellipsized_text(draw, text_lo, hi, label, tint, align=(.5, .5))
    return clicked


def draw_splat_asset_button(ident: str, width: float, *, unit: float, enabled: bool, height: float = 28) -> bool:
    """Scene placement action for a Splat asset."""
    imgui.begin_disabled(not enabled)
    try:
        return draw_browser_button(ident, _T("Place in scene"), width, unit=unit, tone="emphasis",
                                   icon="panels/sidebar/place", height=height)
    finally:
        imgui.end_disabled()


def draw_browser_marquee(lo: tuple[float, float], hi: tuple[float, float], *, unit: float) -> None:
    colors, draw = asset_browser_colors(), imgui.get_window_draw_list()
    draw.add_rect_filled(lo, hi, imgui.get_color_u32((*colors["accent"][:3], .16)), 2 * unit)
    draw.add_rect(lo, hi, imgui.get_color_u32(colors["accent"]), 2 * unit, thickness=unit)


def draw_browser_sort(ident: str, label: str, descending: bool, width: float, *, unit: float,
                      rects: dict[str, tuple[float, float, float, float]]) -> str:
    """Visible rule plus an independent, equal-height direction action."""
    start = imgui.get_cursor_screen_pos()
    action = "menu" if draw_browser_button(ident, label, width - 34 * unit, unit=unit,
                                            icon=material_icon("sort")) else ""
    lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
    rects["sort"] = (lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1])
    imgui.set_cursor_screen_pos((start[0] + width - 28 * unit, start[1]))
    if draw_browser_icon_button(ident + ":reverse", material_icon("descending" if descending else "ascending"),
                                "Reverse order", unit=unit):
        action = "reverse"
    lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
    rects["sort:reverse"] = (lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1])
    return action


def draw_browser_search(ident: str, value: str, width: float, *, unit: float,
                        hint: str = "Search assets") -> tuple[bool, str]:
    colors = asset_browser_colors()
    start = imgui.get_cursor_screen_pos()
    imgui.get_window_draw_list().add_rect_filled(start, (start[0] + width, start[1] + 28 * unit),
                                               imgui.get_color_u32(colors["input"]), 6 * unit)
    draw_centered_icon(imgui.get_window_draw_list(), start, (start[0] + 28 * unit, start[1] + 28 * unit),
                       material_icon("search"), (18 * unit, 18 * unit), colors["muted"])
    imgui.set_cursor_screen_pos((start[0] + 28 * unit, start[1]))
    scope = push_text_input()
    # The pill above is the visible field; the embedded input draws no frame of its own.
    for col in (imgui.Col.FRAME_BG, imgui.Col.FRAME_BG_HOVERED, imgui.Col.FRAME_BG_ACTIVE, imgui.Col.BORDER):
        imgui.push_style_color(col, (0, 0, 0, 0))
    imgui.push_style_var(imgui.StyleVar.FRAME_BORDER_SIZE, 0.0)
    imgui.push_style_var(imgui.StyleVar.FRAME_PADDING, (0, max(0, (28 * unit - imgui.get_font_size()) / 2)))
    imgui.set_next_item_width(max(1, width - 34 * unit))
    try:
        result = imgui.input_text_with_hint(ident, _T(hint), value)
    finally:
        imgui.pop_style_var(2)
        imgui.pop_style_color(4)
        scope.pop()
    return result


def draw_browser_fold(ident: str, label: str, opened: bool, width: float, *, unit: float) -> bool:
    colors = asset_browser_colors()
    if CustomWidgets.invisible_button(ident, (width, 32 * unit), flags=imgui.ButtonFlags.ENABLE_NAV):
        opened = not opened
    lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
    draw = imgui.get_window_draw_list()
    draw.add_line(lo, (hi[0], lo[1]), imgui.get_color_u32(colors["line"]))
    draw_ellipsized_text(draw, lo, (hi[0] - 20 * unit, hi[1]), _T(label), colors["muted"], align=(0, .5))
    draw_centered_icon(draw, (hi[0] - 20 * unit, lo[1]), hi,
                       material_icon("collapse" if opened else "expand"), (14 * unit, 14 * unit), colors["muted"])
    return opened


BROWSER_SECTION_HEADER_HEIGHT = 30.0


def draw_browser_section_plate(lo: tuple[float, float], hi: tuple[float, float], *, unit: float,
                               lifted: bool = False) -> None:
    """The tinted plate one inspector section sits on; ``lifted`` while it is being dragged."""
    colors = asset_browser_colors()
    draw = imgui.get_window_draw_list()
    radius = get_theme().radius.card
    draw_smooth_rect_filled(draw, lo, hi, imgui.get_color_u32(colors["section"]), radius, target="surfaces")
    if lifted:
        draw_smooth_rect(draw, lo, hi, imgui.get_color_u32(colors["accent"]), radius, 1.5 * unit, target="surfaces")


def draw_browser_section_header(ident: str, label: str, opened: bool, width: float, *, unit: float,
                                draggable: bool = True, dragging: bool = False) -> bool:
    """A section title row: a click toggles it, and a draggable one shows its grip on hover.

    Returns whether it was clicked; the caller reads ``imgui.is_item_active()``
    right after to start a drag and ignores a click that ended one.
    """
    colors = asset_browser_colors()
    clicked = CustomWidgets.invisible_button(ident, (width, BROWSER_SECTION_HEADER_HEIGHT * unit),
                                             flags=imgui.ButtonFlags.ENABLE_NAV)
    hovered = imgui.is_item_hovered()
    lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
    draw = imgui.get_window_draw_list()
    if hovered or dragging:
        draw_smooth_rect_filled(draw, lo, hi, imgui.get_color_u32(colors["section_header"]),
                                get_theme().radius.card, target="surfaces")
        imgui.set_mouse_cursor(imgui.MouseCursor.HAND)
    grip = 20 * unit
    if draggable and (hovered or dragging):
        draw_centered_icon(draw, (lo[0] + 2 * unit, lo[1]), (lo[0] + grip, hi[1]), material_icon("drag_handle"),
                           (14 * unit, 14 * unit), colors["text"] if dragging else colors["muted"])
    draw_ellipsized_text(draw, (lo[0] + grip, lo[1]), (hi[0] - 24 * unit, hi[1]), _T(label),
                         colors["text"] if hovered or dragging else colors["muted"], align=(0, .5))
    draw_centered_icon(draw, (hi[0] - 24 * unit, lo[1]), (hi[0] - 4 * unit, hi[1]),
                       material_icon("collapse" if opened else "expand"), (14 * unit, 14 * unit), colors["muted"])
    if hovered and draggable and not dragging:
        request_item_tooltip(_T("Drag to reorder"))
    return clicked


def draw_browser_chip(ident: str, label: str, *, unit: float) -> bool:
    width = imgui.calc_text_size(label)[0] + 14 * unit
    return draw_browser_button(ident, label, width, unit=unit, height=23)


def draw_browser_stars(ident: str, rating: int, width: float, *, unit: float) -> int:
    colors = asset_browser_colors()
    start = imgui.get_cursor_screen_pos()
    draw_ellipsized_text(imgui.get_window_draw_list(), start, (start[0] + 45 * unit, start[1] + 28 * unit),
                         _T("Rating"), colors["muted"], align=(0, .5))
    for index in range(1, 6):
        imgui.set_cursor_screen_pos((start[0] + width - (6 - index) * 24 * unit, start[1]))
        if CustomWidgets.invisible_button(ident + str(index), (24 * unit, 28 * unit), flags=imgui.ButtonFlags.ENABLE_NAV):
            rating = 0 if rating == index else index
        lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        selected = index <= rating
        neon_selected = selected and get_theme().name == "neon"
        if neon_selected:
            draw_settings_selection(imgui.get_window_draw_list(), lo, hi, selected=True,
                                    radius=5 * unit, inset=2 * unit, inner_radius=3 * unit,
                                    thickness=unit, accent=colors["primary"])
        draw_ellipsized_text(imgui.get_window_draw_list(), lo, hi, "★" if index <= rating else "☆",
                             colors["on_primary"] if neon_selected else colors["accent"] if selected else colors["muted"], align=(.5, .5))
    imgui.set_cursor_screen_pos((start[0], start[1] + 34 * unit))
    return rating


def draw_browser_icon_button(ident: str, icon: str, tooltip: str, *, unit: float,
                             active: bool = False, tone: str = "",
                             size: tuple[float, float] = (28, 28), icon_size: float = 18) -> bool:
    """Tool icons have no plate at rest, a plate on hover and a raised plate
    with a light glyph while on. ``tone="close"`` keeps that shape and only
    takes the close color while hovered or pressed."""
    colors = asset_browser_colors()
    clicked = CustomWidgets.invisible_button(ident, (size[0] * unit, size[1] * unit), flags=imgui.ButtonFlags.ENABLE_NAV)
    lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
    hovered = imgui.is_item_hovered()
    pressed = imgui.is_item_active()
    draw = imgui.get_window_draw_list()
    neon = get_theme().name == "neon"
    neon_disabled = neon and bool(imgui.get_item_flags() & _ITEM_DISABLED)
    neon_highlight = (neon and not neon_disabled and tone not in {"danger", "close"} and
                      (active or hovered or pressed or tone in {"primary", "import_action"}))
    if neon_highlight:
        fill = colors["primary_pressed"] if pressed else colors["primary_hover"] if hovered else colors["primary"]
        draw_settings_selection(draw, lo, hi, selected=True, radius=5 * unit,
                                inset=2 * unit, inner_radius=3 * unit, thickness=unit, accent=fill)
    else:
        if tone == "close":
            base: Color | None = colors["close_pressed"] if pressed else colors["close_hover"] if hovered else None
        elif neon_disabled:
            base = colors["bg"]
        elif tone:
            base = colors[tone]
        elif active:
            base = colors["icon_on"]
        elif hovered:
            base = colors["hover"]
        else:
            # Neon keeps its authored resting plate; elsewhere a tool icon is bare.
            base = colors["bg"] if neon else None
        if base is not None:
            fill = base if tone == "close" else browser_button_feedback(ident, base, active=active or bool(tone))
            draw.add_rect_filled(lo, hi, imgui.get_color_u32(fill), 5 * unit)
    if neon_disabled:
        tint = colors["muted"]
    elif neon_highlight:
        tint = colors["on_primary"]
    elif tone == "close":
        tint = colors["on_close"] if hovered or pressed else colors["muted"]
    elif tone in {"primary", "import_action"}:
        tint = colors["on_primary_pressed"] if pressed else colors["on_primary"]
    elif tone:
        tint = colors["on_action"]
    else:
        tint = colors["text"] if active or hovered else colors["muted"]
    draw_centered_icon(draw, lo, hi, icon, (icon_size * unit, icon_size * unit), tint)
    if hovered:
        request_item_tooltip(_T(tooltip))
    return clicked


def draw_browser_toolbar(ident: str, search: str, width: float, *, unit: float,
                         title: str = "", filtered: bool = False,
                         inspector: bool = False, filter_count: int = 0,
                         transfer_label: str = "", transfer_fraction: float | None = None) -> BrowserToolbarResult:
    """One 28-unit row; 6-unit action gaps and 12-unit gaps between groups."""
    start = imgui.get_cursor_screen_pos()
    label = "+ " + _T("Import")
    import_width = max(64 * unit, imgui.calc_text_size(label)[0] + 20 * unit)
    controls_width = min(width, (286 if width < 480 * unit else 350) * unit)
    search_width = controls_width - 120 * unit - import_width
    x = start[0] + width - controls_width
    controls = {}
    drag = (0.0, 0.0)
    action = ""
    drag_width = x - start[0] - 12 * unit
    if transfer_label and drag_width >= 64 * unit:
        imgui.set_cursor_screen_pos(start)
        if draw_browser_button(ident + ":transfer", transfer_label, min(drag_width, 220 * unit), unit=unit):
            action = "transfer"
        lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        controls["transfer"] = (*lo, hi[0]-lo[0], hi[1]-lo[1])
        if transfer_fraction is not None:
            colors = asset_browser_colors()
            imgui.get_window_draw_list().add_line((lo[0],hi[1]-2*unit),
                (lo[0]+(hi[0]-lo[0])*min(1,max(.02,transfer_fraction)),hi[1]-2*unit),
                imgui.get_color_u32(colors["import_action"]),2*unit)
    elif drag_width > 0:
        _hovered, drag = draw_window_drag_handle(ident + ":drag", (drag_width, 28 * unit))
        controls["drag"] = (start[0], start[1], drag_width, 28 * unit)
    if title and not transfer_label and width > controls_width + 90 * unit:
        colors = asset_browser_colors()
        draw_ellipsized_text(imgui.get_window_draw_list(), start, (x - 12 * unit, start[1] + 28 * unit),
                            _T(title), colors["text"], align=(0, .5))
    imgui.set_cursor_screen_pos((x, start[1]))
    changed, value = draw_browser_search(ident + ":search", search, search_width, unit=unit)
    controls["search"] = (x, start[1], search_width, 28 * unit)
    x += search_width + 12 * unit
    for key, icon, tooltip, active in (("filter", "filter", "Filter", filtered),
                                       ("display", "settings", "Display options", False),
                                       ("inspector", "properties", "Properties", inspector)):
        imgui.set_cursor_screen_pos((x, start[1]))
        if draw_browser_icon_button(ident + ":" + key, material_icon(icon), tooltip, unit=unit, active=active):
            action = key
        lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        controls[key] = (lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1])
        if key == "filter" and filter_count:
            colors, draw = asset_browser_colors(), imgui.get_window_draw_list()
            center = (hi[0], lo[1] + 2 * unit)
            if get_theme().name != "neon":
                # A ring of the window color separates the count from an "on" plate.
                draw.add_circle_filled(center, 9 * unit, imgui.get_color_u32(colors["bg"]))
            draw.add_circle_filled(center, 7 * unit, imgui.get_color_u32(colors["badge"]))
            draw_ellipsized_text(draw, (hi[0] - 7 * unit, lo[1] - 5 * unit),
                                (hi[0] + 7 * unit, lo[1] + 9 * unit), str(filter_count),
                                colors["on_badge"], align=(.5, .5))
        x += 34 * unit
    if get_theme().name != "neon":
        colors = asset_browser_colors()
        imgui.get_window_draw_list().add_line((x, start[1] + 7 * unit), (x, start[1] + 21 * unit),
                                              imgui.get_color_u32(colors["line"]), max(1.0, unit))
    imgui.set_cursor_screen_pos((x + 6 * unit, start[1]))
    compact_transfer = bool(transfer_label and drag_width < 64 * unit)
    if draw_browser_button(ident + ":import", _T("Status") if compact_transfer else label, import_width, unit=unit, tone="import_action"):
        action = "transfer" if compact_transfer else "import"
    lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
    controls["import"] = (lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1])
    if compact_transfer:
        controls["transfer"] = controls["import"]
        if imgui.is_item_hovered():
            request_item_tooltip(transfer_label)
    imgui.set_cursor_screen_pos((start[0], start[1] + 49 * unit))
    return BrowserToolbarResult(changed, value, action, controls, drag)


def draw_browser_navigation(ident: str, label: str, icon: str, count: int | None, *,
                            selected: bool, width: float, unit: float) -> bool:
    colors = asset_browser_colors()
    imgui.push_style_color(imgui.Col.HEADER, colors["selected"])
    try:
        clicked = imgui.selectable("##" + ident, selected, size=(width, 30 * unit))[0]
    finally:
        imgui.pop_style_color()
    lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
    draw = imgui.get_window_draw_list()
    hovered, pressed = imgui.is_item_hovered(), imgui.is_item_active()
    neon_disabled = get_theme().name == "neon" and bool(imgui.get_item_flags() & _ITEM_DISABLED)
    neon_highlight = get_theme().name == "neon" and not neon_disabled and (selected or hovered or pressed)
    if neon_highlight:
        fill = colors["primary_pressed"] if pressed else colors["primary_hover"] if hovered else colors["primary"]
        draw_settings_selection(draw, lo, hi, selected=True, radius=5 * unit,
                                inset=2 * unit, inner_radius=3 * unit, thickness=unit, accent=fill)
    icon_hi = (lo[0] + _NAV_ICON_RIGHT * unit, hi[1])
    draw_centered_icon(draw, (lo[0] + _NAV_ICON_LEFT * unit, lo[1]), icon_hi, icon,
                       (16 * unit, 16 * unit), colors["on_primary"] if neon_highlight else colors["accent"] if selected and not neon_disabled else colors["muted"])
    count_width = max(32 * unit, imgui.calc_text_size(str(count))[0] + 10 * unit) if count is not None else 0
    draw_ellipsized_text(draw, (icon_hi[0] + _NAV_LABEL_GAP * unit, lo[1]), (hi[0] - count_width, hi[1]),
                        _T(label), colors["on_primary"] if neon_highlight else colors["text"], align=(0, .5))
    if count is not None:
        draw_ellipsized_text(draw, (hi[0] - count_width, lo[1]), (hi[0] - 5 * unit, hi[1]),
                            str(count), colors["on_primary"] if neon_highlight else colors["muted"], align=(1, .5))
    return clicked


# Right-hand lane of the chrome's three 28-unit actions with their gaps.
BROWSER_CHROME_ACTIONS_WIDTH = 118.0


def draw_asset_browser_chrome(ident: str, width: float, sidebar: float, *, unit: float = 1.0,
                              maximized: bool = False) -> BrowserChromeResult:
    """Brand, drag area and window actions on the toolbar's 28-unit row.

    The actions are More, Maximize/Restore (reported as ``maximize``) and
    Close; ``BROWSER_CHROME_ACTIONS_WIDTH`` reserves their lane.

    The brand shares the navigation column below it (icon centre and label
    start), so the sidebar reads as one aligned list.
    """
    start = imgui.get_cursor_screen_pos()
    _hovered, delta = draw_window_drag_handle(ident + ":brand", (sidebar, 36 * unit))
    colors = asset_browser_colors()
    draw = imgui.get_window_draw_list()
    row = start[0] + BROWSER_SIDEBAR_PADDING * unit
    draw_centered_icon(draw, (row + _NAV_ICON_LEFT * unit, start[1]),
                       (row + _NAV_ICON_RIGHT * unit, start[1] + 28 * unit), material_icon("library"),
                       (18 * unit, 18 * unit), colors["text"])
    draw.add_text((row + (_NAV_ICON_RIGHT + _NAV_LABEL_GAP) * unit,
                   start[1] + (28 * unit - imgui.get_text_line_height()) * .5),
                  imgui.get_color_u32(colors["text"]), _T("Asset Library"))
    # Palette themes close with a toolbar-shaped action; Neon keeps its circle.
    toolbar_close = is_palette_theme(get_theme())
    actions = {}
    chosen = ""
    window_icon = "window_unmaximize" if maximized else "window_maximize"
    window_label = "Restore window size" if maximized else "Maximize window"
    buttons = (("more", "more", "More actions"), ("maximize", window_icon, window_label), ("close", "close", "Close"))
    for i, (key, icon, label) in enumerate(buttons):
        imgui.set_cursor_screen_pos((start[0] + width - (96 - i * 34) * unit, start[1]))
        if key == "close" and not toolbar_close:
            clicked = draw_header_close_button(ident + ":close", 28 * unit)
        else:
            clicked = draw_browser_icon_button(ident + ":" + key, material_icon(icon), label, unit=unit,
                                               tone="close" if key == "close" else "",
                                               active=key == "maximize" and maximized)
        if clicked:
            if key == "more":
                imgui.open_popup(ident + ":menu")
            else:
                chosen = key
        lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        actions[key] = (lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1])
    with browser_popup_surface():
        if imgui.begin_popup(ident + ":menu"):
            try:
                for key, label in (("refresh", "Refresh history"), ("remove_missing", "Remove invalid assets"),
                                   ("reset", "Restore default layout")):
                    if imgui.menu_item(_T(label))[0]:
                        chosen = key
                    lo, hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
                    actions[key] = (lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1])
            finally:
                imgui.end_popup()
    imgui.set_cursor_screen_pos((start[0], start[1] + 49 * unit))
    return BrowserChromeResult(delta, chosen, (start[0], start[1], sidebar, 30 * unit), actions)
